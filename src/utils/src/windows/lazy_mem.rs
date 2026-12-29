// Copyright 2026 The libkrun Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//! Guest RAM that is only reserved, and committed where it is first touched.
//!
//! Windows does not overcommit. RAM committed up front is charged against the system commit
//! limit (RAM plus page file) for the VM's whole life, however little of it the guest uses, so
//! a few idle VMs exhaust the commit limit while physical memory stays free. A region
//! registered here is decommitted at once and stays reserved; WHP keeps it mapped.
//!
//! - A guest access to an uncommitted page exits with `MemoryAccess`, and [`commit_gpa`]
//!   commits its chunk so the instruction completes on resume.
//! - A host access in user mode faults, and a vectored exception handler commits the chunk.
//! - The kernel raises no exception for a user buffer it is handed: a read or write into an
//!   uncommitted buffer just fails. So every buffer the guest gives a device is committed with
//!   [`ensure`] when its descriptor is read.
//! - [`release`] decommits the whole chunks of a free page report, which gives back the
//!   commit charge as well as the RAM.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Once, RwLock};

use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_DECOMMIT, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

/// Commit granularity: the allocation granularity, 16 pages, keeps the number of exits and
/// faults low without committing much the guest did not touch.
pub const CHUNK: usize = 64 * 1024;

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

/// Exits in a row for the same chunk after which [`commit_gpa`] stops claiming the access,
/// so that an access committing cannot fix ends in an error instead of a silent spin.
const RETRIES: u32 = 64;

struct Region {
    gpa: u64,
    host: usize,
    size: usize,
    /// One bit per chunk: set while the chunk is committed.
    committed: Box<[AtomicU64]>,
}

impl Region {
    fn chunk_of_host(&self, addr: usize) -> Option<usize> {
        addr.checked_sub(self.host)
            .filter(|offset| *offset < self.size)
            .map(|offset| offset / CHUNK)
    }

    fn is_committed(&self, chunk: usize) -> bool {
        self.committed[chunk / 64].load(Ordering::Acquire) & (1 << (chunk % 64)) != 0
    }

    /// Commits a chunk. Committing a committed page keeps its contents, so racing callers
    /// are harmless.
    fn commit(&self, chunk: usize) -> bool {
        let start = chunk * CHUNK;
        let len = CHUNK.min(self.size - start);
        // SAFETY: the range lies inside a reservation this process made for guest RAM.
        let addr = unsafe {
            VirtualAlloc(
                (self.host + start) as *const c_void,
                len,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if addr.is_null() {
            return false;
        }
        self.committed[chunk / 64].fetch_or(1 << (chunk % 64), Ordering::AcqRel);
        true
    }

    fn decommit(&self, chunk: usize) {
        let start = chunk * CHUNK;
        let len = CHUNK.min(self.size - start);
        // Cleared first: a racing `ensure` then commits again rather than trusting a stale bit.
        self.committed[chunk / 64].fetch_and(!(1 << (chunk % 64)), Ordering::AcqRel);
        // SAFETY: the range lies inside a reservation this process made for guest RAM, and
        // its contents are given up by the caller.
        unsafe { VirtualFree((self.host + start) as *mut c_void, len, MEM_DECOMMIT) };
    }
}

// shortcut: regions are never unregistered, because libkrun runs one VM per process and
// keeps its RAM until the process ends. A process that frees guest RAM and starts another VM
// would need an unregister call.
static REGIONS: RwLock<Vec<Region>> = RwLock::new(Vec::new());
static HANDLER: Once = Once::new();

/// Decommits `size` bytes of guest RAM at `host`, mapped at `gpa`, and commits them again
/// where they are touched. Its contents are discarded, so call it before anything is written.
///
/// # Safety
///
/// `host` must be the start of `size` bytes this process reserved for guest RAM, which stay
/// reserved for the life of the process.
pub unsafe fn register(gpa: u64, host: *mut u8, size: usize) -> std::io::Result<()> {
    HANDLER.call_once(|| {
        // SAFETY: the handler only reads the exception record and commits pages inside
        // registered regions.
        unsafe { AddVectoredExceptionHandler(1, Some(on_access_violation)) };
    });
    // SAFETY: the caller vouches for the range, and nothing has been written to it yet.
    if unsafe { VirtualFree(host.cast(), size, MEM_DECOMMIT) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let chunks = size.div_ceil(CHUNK);
    REGIONS.write().unwrap().push(Region {
        gpa,
        host: host as usize,
        size,
        committed: (0..chunks.div_ceil(64))
            .map(|_| AtomicU64::new(0))
            .collect(),
    });
    Ok(())
}

/// Called on a `MemoryAccess` exit. True when `gpa` is registered guest RAM and its chunk is
/// committed now, so the vCPU resumes and retries the instruction; false when the access is
/// not one committing can fix, such as MMIO.
pub fn commit_gpa(gpa: u64) -> bool {
    thread_local! {
        static LAST: std::cell::Cell<(u64, u32)> = const { std::cell::Cell::new((u64::MAX, 0)) };
    }
    let regions = REGIONS.read().unwrap();
    let Some((region, chunk)) = regions.iter().find_map(|r| {
        gpa.checked_sub(r.gpa)
            .filter(|offset| *offset < r.size as u64)
            .map(|offset| (r, offset as usize / CHUNK))
    }) else {
        return false;
    };
    // Another vCPU may have committed the chunk between this one's exit and now, so a
    // committed chunk is retried, but not forever.
    let key = region.gpa + (chunk * CHUNK) as u64;
    let tries = LAST.with(|last| {
        let (seen, count) = last.get();
        let count = if seen == key { count + 1 } else { 1 };
        last.set((key, count));
        count
    });
    tries <= RETRIES && region.commit(chunk)
}

/// Commits every chunk of guest RAM within `len` bytes at `host`, before the kernel reads or
/// writes them. Addresses outside registered regions are left alone.
pub fn ensure(host: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let regions = REGIONS.read().unwrap();
    let (start, end) = (host as usize, host as usize + len);
    for region in regions.iter() {
        let from = start.max(region.host);
        let to = end.min(region.host + region.size);
        if from >= to {
            continue;
        }
        let (first, last) = (
            region.chunk_of_host(from).unwrap(),
            region.chunk_of_host(to - 1).unwrap(),
        );
        for chunk in first..=last {
            if !region.is_committed(chunk) {
                region.commit(chunk);
            }
        }
    }
}

/// Gives back the guest RAM within `len` bytes at `host`, whose contents the guest gave up:
/// whole chunks are decommitted. Returns the parts at both ends that do not fill a chunk, for
/// the caller to discard the usual way, or `None` when the range is no registered RAM.
pub fn release(host: *mut u8, len: usize) -> Option<[(usize, usize); 2]> {
    let regions = REGIONS.read().unwrap();
    let (start, end) = (host as usize, host as usize + len);
    let region = regions
        .iter()
        .find(|r| start >= r.host && end <= r.host + r.size)?;
    let first = (start - region.host).div_ceil(CHUNK);
    // The last chunk may be short: it ends with the region.
    let last = if end == region.host + region.size {
        region.size.div_ceil(CHUNK)
    } else {
        (end - region.host) / CHUNK
    };
    if first >= last {
        return Some([(start, len), (end, 0)]);
    }
    for chunk in first..last {
        region.decommit(chunk);
    }
    let head_end = region.host + first * CHUNK;
    let tail_start = (region.host + last * CHUNK).min(end);
    Some([(start, head_end - start), (tail_start, end - tail_start)])
}

unsafe extern "system" fn on_access_violation(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes a valid EXCEPTION_POINTERS to a vectored handler.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let addr = record.ExceptionInformation[1];
    // The write lock is held only while a region is registered at start; a faulting thread
    // must never wait on it.
    let Ok(regions) = REGIONS.try_read() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    for region in regions.iter() {
        if let Some(chunk) = region.chunk_of_host(addr) {
            return match region.commit(chunk) {
                true => EXCEPTION_CONTINUE_EXECUTION,
                false => EXCEPTION_CONTINUE_SEARCH,
            };
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };

    fn state(addr: usize) -> u32 {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        unsafe {
            VirtualQuery(
                addr as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        info.State
    }

    /// Commits a reservation the way vm-memory does, then hands it to `register`.
    fn region(size: usize, gpa: u64) -> *mut u8 {
        let host = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!host.is_null());
        unsafe { register(gpa, host, size) }.unwrap();
        host
    }

    #[test]
    fn touched_chunks_are_committed_and_released_chunks_given_back() {
        let size = 8 * CHUNK + 4096;
        let host = region(size, 1 << 40);
        let at = |chunk: usize| host as usize + chunk * CHUNK;
        assert_ne!(
            state(at(0)),
            MEM_COMMIT,
            "registered RAM starts uncommitted"
        );

        // A user-mode write faults and the handler commits only that chunk.
        unsafe { host.add(3 * CHUNK + 5).write_volatile(7) };
        assert_eq!(state(at(3)), MEM_COMMIT);
        assert_ne!(state(at(2)), MEM_COMMIT);
        assert_eq!(unsafe { host.add(3 * CHUNK + 5).read_volatile() }, 7);

        // What the kernel will write into is committed beforehand, the short last chunk too.
        ensure(unsafe { host.add(CHUNK - 1) }, 2);
        assert_eq!((state(at(0)), state(at(1))), (MEM_COMMIT, MEM_COMMIT));
        ensure(unsafe { host.add(size - 1) }, 1);
        assert_eq!(state(at(8)), MEM_COMMIT);

        // A vCPU exit on guest RAM commits; one elsewhere is not ours.
        assert!(commit_gpa((1 << 40) + 5 * CHUNK as u64));
        assert_eq!(state(at(5)), MEM_COMMIT);
        assert!(!commit_gpa(1 << 20));

        // A free page report gives back whole chunks and returns the rest.
        let parts = release(unsafe { host.add(CHUNK / 2) }, 4 * CHUNK).unwrap();
        assert_eq!(parts[0], (host as usize + CHUNK / 2, CHUNK / 2));
        assert_eq!(parts[1], (host as usize + 4 * CHUNK, CHUNK / 2));
        assert_ne!(state(at(1)), MEM_COMMIT);
        assert_ne!(state(at(3)), MEM_COMMIT);
        assert_eq!(state(at(0)), MEM_COMMIT);
        // Touched again, a released chunk reads as zeros.
        assert_eq!(unsafe { host.add(3 * CHUNK + 5).read_volatile() }, 0);
        let mut elsewhere = 0u8;
        assert!(release(&mut elsewhere, 1).is_none());

        unsafe { VirtualFree(host.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn an_access_committing_cannot_fix_stops_being_claimed() {
        let host = region(CHUNK, 1 << 41);
        let claimed = (0..RETRIES + 5).filter(|_| commit_gpa(1 << 41)).count();
        assert_eq!(claimed, RETRIES as usize);
        unsafe {
            VirtualFree(
                host.cast(),
                0,
                windows_sys::Win32::System::Memory::MEM_RELEASE,
            )
        };
    }
}
