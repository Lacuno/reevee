//! A list with a fixed room for entries, in memory pages of its own from the system: a page takes memory once it is
//! written, and dropping the list gives all of them back at once. (The pages that `Vec` freed stayed with the
//! allocator: 450 MB in a scene with many points, just before the pictures need the most.)
use std::alloc::Layout;

pub(super) struct PagedList<T: Copy> {
    first_entry: *mut T,
    entry_count: usize,
    capacity: usize,
}

// SAFETY: it owns its memory, as a `Vec` does
unsafe impl<T: Copy + Send> Send for PagedList<T> {}
unsafe impl<T: Copy + Sync> Sync for PagedList<T> {}

unsafe extern "C" {
    fn mmap(address: *mut u8, bytes: usize, protection: i32, flags: i32, file: i32, offset: i64) -> *mut u8;
    fn munmap(address: *mut u8, bytes: usize) -> i32;
}
const READ_AND_WRITE: i32 = 3;
const PRIVATE_WITHOUT_FILE: i32 = 0x1002; // (MAP_PRIVATE | MAP_ANON)

impl<T: Copy> PagedList<T> {
    pub(super) fn new(capacity: usize) -> Self {
        let first_entry = if capacity == 0 {
            std::ptr::NonNull::dangling().as_ptr()
        } else if let Some(allocator_layout) = Self::allocator_layout_if_small(capacity) {
            // SAFETY: the layout is not of size 0
            let first_byte = unsafe { std::alloc::alloc(allocator_layout) };
            if first_byte.is_null() {
                std::alloc::handle_alloc_error(allocator_layout)
            }
            first_byte.cast()
        } else {
            let mapped_byte_count = capacity * size_of::<T>();
            // SAFETY: a new private mapping, aligned to a page
            let first_byte = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    mapped_byte_count,
                    READ_AND_WRITE,
                    PRIVATE_WITHOUT_FILE,
                    -1,
                    0,
                )
            };
            assert!(first_byte as isize != -1, "no memory for {capacity} entries");
            first_byte.cast()
        };
        PagedList {
            first_entry,
            entry_count: 0,
            capacity,
        }
    }

    /// Lists under 256 KB come from the allocator.
    fn allocator_layout_if_small(capacity: usize) -> Option<Layout> {
        let array_layout = Layout::array::<T>(capacity).ok()?;
        (array_layout.size() < 1 << 18).then_some(array_layout)
    }

    pub(super) fn clear(&mut self) {
        self.entry_count = 0;
    }

    pub(super) fn push(&mut self, entry: T) {
        assert!(self.entry_count < self.capacity);
        // SAFETY: there is room for it, as just tested
        unsafe { self.first_entry.add(self.entry_count).write(entry) };
        self.entry_count += 1;
    }
}

impl<T: Copy> std::ops::Deref for PagedList<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: the first `length` entries are written
        unsafe { std::slice::from_raw_parts(self.first_entry, self.entry_count) }
    }
}

impl<T: Copy> std::ops::DerefMut for PagedList<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above
        unsafe { std::slice::from_raw_parts_mut(self.first_entry, self.entry_count) }
    }
}

impl<T: Copy> Drop for PagedList<T> {
    fn drop(&mut self) {
        if self.capacity == 0 {
            return;
        }
        // SAFETY: exactly what `new` took, the same way
        match Self::allocator_layout_if_small(self.capacity) {
            Some(allocator_layout) => unsafe { std::alloc::dealloc(self.first_entry.cast(), allocator_layout) },
            None => unsafe {
                munmap(self.first_entry.cast(), self.capacity * size_of::<T>());
            },
        }
    }
}
