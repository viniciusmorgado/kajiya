//! Typed generational handles and the slot map that hands them out.
//!
//! A handle is a slot index plus the generation of the slot when the handle
//! was created. Removing an entry bumps the slot's generation, so stale
//! handles are detected instead of silently aliasing a newer entry. Values
//! are kept densely packed (removal swaps the last value in), which is what
//! the renderer iterates every frame.

use std::marker::PhantomData;

/// Slot index and generation; the untyped part of every handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RawHandle {
    pub index: u32,
    pub generation: u32,
}

/// A typed handle (see [`MeshId`], [`InstanceId`]).
pub trait SlotKey: Copy + Eq + std::fmt::Debug {
    fn from_raw(raw: RawHandle) -> Self;
    fn raw(self) -> RawHandle;
}

macro_rules! define_handle {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(RawHandle);

        impl $name {
            /// The slot index. For meshes it is also the index of the mesh
            /// in the GPU mesh buffer.
            pub fn index(self) -> u32 {
                self.0.index
            }

            pub fn generation(self) -> u32 {
                self.0.generation
            }
        }

        impl SlotKey for $name {
            fn from_raw(raw: RawHandle) -> Self {
                Self(raw)
            }

            fn raw(self) -> RawHandle {
                self.0
            }
        }
    };
}

define_handle!(
    /// A mesh uploaded with [`WorldRenderer::add_mesh`](super::super::WorldRenderer::add_mesh).
    MeshId
);
define_handle!(
    /// A mesh instance placed with
    /// [`WorldRenderer::add_instance`](super::super::WorldRenderer::add_instance).
    InstanceId
);

#[derive(Clone, Copy, Debug)]
struct Slot {
    generation: u32,
    /// Index into the dense arrays, or `None` when the slot is free.
    dense: Option<u32>,
}

/// Values addressed by generational keys, stored densely.
#[derive(Clone, Debug)]
pub struct SlotMap<K: SlotKey, V> {
    slots: Vec<Slot>,
    free: Vec<u32>,
    values: Vec<V>,
    keys: Vec<K>,
    marker: PhantomData<K>,
}

impl<K: SlotKey, V> Default for SlotMap<K, V> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            values: Vec::new(),
            keys: Vec::new(),
            marker: PhantomData,
        }
    }
}

impl<K: SlotKey, V> SlotMap<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, value: V) -> K {
        let dense = self.values.len() as u32;
        let raw = match self.free.pop() {
            Some(index) => {
                let slot = &mut self.slots[index as usize];
                slot.dense = Some(dense);
                RawHandle {
                    index,
                    generation: slot.generation,
                }
            }
            None => {
                self.slots.push(Slot {
                    generation: 0,
                    dense: Some(dense),
                });
                RawHandle {
                    index: self.slots.len() as u32 - 1,
                    generation: 0,
                }
            }
        };
        let key = K::from_raw(raw);
        self.values.push(value);
        self.keys.push(key);
        key
    }

    fn dense_index(&self, key: K) -> Option<usize> {
        let raw = key.raw();
        let slot = self.slots.get(raw.index as usize)?;
        (slot.generation == raw.generation)
            .then_some(slot.dense)
            .flatten()
            .map(|d| d as usize)
    }

    pub fn contains(&self, key: K) -> bool {
        self.dense_index(key).is_some()
    }

    pub fn get(&self, key: K) -> Option<&V> {
        self.dense_index(key).map(|i| &self.values[i])
    }

    pub fn get_mut(&mut self, key: K) -> Option<&mut V> {
        self.dense_index(key).map(|i| &mut self.values[i])
    }

    /// Removes the value; `key` and its copies become stale.
    pub fn remove(&mut self, key: K) -> Option<V> {
        let dense = self.dense_index(key)?;
        let raw = key.raw();
        let slot = &mut self.slots[raw.index as usize];
        slot.dense = None;
        slot.generation = slot.generation.wrapping_add(1);
        self.free.push(raw.index);

        let value = self.values.swap_remove(dense);
        self.keys.swap_remove(dense);
        // The last value moved into `dense`.
        if let Some(moved) = self.keys.get(dense) {
            self.slots[moved.raw().index as usize].dense = Some(dense as u32);
        }
        Some(value)
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Values in dense order (which changes when values are removed).
    pub fn values(&self) -> &[V] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [V] {
        &mut self.values
    }

    /// Keys in the same order as [`SlotMap::values`].
    pub fn keys(&self) -> &[K] {
        &self.keys
    }

    pub fn iter(&self) -> impl Iterator<Item = (K, &V)> {
        self.keys.iter().copied().zip(self.values.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_remove() {
        let mut map: SlotMap<InstanceId, &str> = SlotMap::new();
        let a = map.insert("a");
        let b = map.insert("b");
        let c = map.insert("c");
        assert_eq!(map.len(), 3);
        assert_eq!(map.get(b), Some(&"b"));

        assert_eq!(map.remove(a), Some("a"));
        assert!(!map.contains(a));
        assert_eq!(map.get(a), None);
        assert_eq!(map.remove(a), None);
        // `c` was moved into the hole and is still reachable.
        assert_eq!(map.get(c), Some(&"c"));
        assert_eq!(map.get(b), Some(&"b"));
        assert_eq!(map.values().len(), 2);
        assert_eq!(map.keys().len(), 2);
        for (key, value) in map.iter() {
            assert_eq!(map.get(key), Some(value));
        }
    }

    #[test]
    fn stale_handles_do_not_alias_reused_slots() {
        let mut map: SlotMap<MeshId, u32> = SlotMap::new();
        let a = map.insert(1);
        map.remove(a);
        let b = map.insert(2);
        assert_eq!(a.index(), b.index());
        assert_ne!(a.generation(), b.generation());
        assert_eq!(map.get(a), None);
        assert_eq!(map.get(b), Some(&2));
        *map.get_mut(b).unwrap() = 3;
        assert_eq!(map.values(), &[3]);
    }

    #[test]
    fn removing_the_last_value() {
        let mut map: SlotMap<InstanceId, u32> = SlotMap::new();
        let a = map.insert(1);
        let b = map.insert(2);
        assert_eq!(map.remove(b), Some(2));
        assert_eq!(map.get(a), Some(&1));
        assert!(map.remove(a).is_some());
        assert!(map.is_empty());
    }
}
