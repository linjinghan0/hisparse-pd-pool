# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Packed Main KV layout shared by the private Host provider and PD producer."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MainKVLayout:
    """One object per block, one fixed-size page per layer in registration order."""

    block_size: int
    row_bytes: int
    layers: tuple[str, ...]

    def __post_init__(self):
        if self.block_size <= 0 or self.row_bytes <= 0 or not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError("Invalid Main KV geometry")

    @property
    def page_bytes(self) -> int:
        return self.block_size * self.row_bytes

    @property
    def object_bytes(self) -> int:
        # A full page of slack also handles a business object at the pool origin.
        return (len(self.layers) + 1) * self.page_bytes

    @property
    def max_pages(self) -> int:
        # The slot mapper gathers IDs via fp32. Resolve uses signed int32 rows.
        return min((2**31 - 1) // self.block_size, 2**24)

    def place(self, address: int, origin: int, *, null: bool = False) -> tuple[int, int]:
        """Return the first layer's page ID and the offset inside the allocation."""
        if address < origin:
            raise ValueError("MemCache object below the configured HiSparse page window")
        page, remainder = divmod(address - origin, self.page_bytes)
        if remainder or (not null and page == 0):
            page += 1
        if page >= self.max_pages:
            raise ValueError("MemCache address falls outside the fixed HiSparse page window")
        return page, page * self.page_bytes - (address - origin)

    def payload_gva(self, gva: int, pool_gva: int) -> int:
        """PD v1 derives the padding from the shared pool, never from a rank's DVA."""
        if not 0 < pool_gva <= gva <= 2**64 - self.object_bytes:
            raise ValueError("Invalid Main KV object range")
        _, padding = self.place(gva, pool_gva)
        return gva + padding

    def mapped_page(self, gva: int, pool_gva: int, dva: int, base: int) -> int:
        """A reader must address the producer's exact byte offset or reject the view."""
        page, padding = self.place(dva, base)
        if gva + padding != self.payload_gva(gva, pool_gva):
            raise ValueError("Published Main KV padding is incompatible with this device mapping")
        return page
