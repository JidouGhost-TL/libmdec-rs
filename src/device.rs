//! Low-level hardware-faithful PS1 MDEC device (`MDEC0` / `MDEC1` MMIO & DMA).
//!
//! Emulates the silicon FIFO state machine, `MDECSTAT` status register,
//! `MDECCTRL` reset/DMA-enable bits, and commands `MDEC(0)`..`MDEC(7)`.
//!
//! Zero heap allocations: all FIFOs, quantization tables, scale table, and
//! working 8×8 block buffers live inline inside [`MdecDevice`].

use crate::color::{
    convert_mono_4bit, convert_mono_8bit, convert_subblock_rgb15, convert_subblock_rgb24,
};
use crate::idct::{idct_2d_default_with_ac, idct_2d_general_with_ac};
use crate::registers::{
    BlockId, CommandOpcode, HardwareDepth, CMD_DEPTH_SHIFT, CMD_QUANT_COLOR_BIT, CMD_SET_BIT15_BIT,
    CMD_SIGNED_BIT, CTRL_ENABLE_DMA_IN, CTRL_ENABLE_DMA_OUT, CTRL_RESET, STAT_CMD_BUSY,
    STAT_CURRENT_BLOCK_SHIFT, STAT_DATA_IN_FIFO_FULL, STAT_DATA_IN_REQ, STAT_DATA_OUT_FIFO_EMPTY,
    STAT_DATA_OUT_REQ, STAT_OUTPUT_DEPTH_SHIFT, STAT_OUTPUT_SIGNED, STAT_REMAINING_MASK,
    STAT_SET_BIT15,
};
use crate::rle::RleBlockDecoder;
use crate::tables::{DEFAULT_QUANT_CHROMA, DEFAULT_QUANT_LUMA, DEFAULT_SCALE_TABLE};

/// Hardware Data-In FIFO capacity in 32-bit words (32 words = 128 bytes).
pub const DATA_IN_FIFO_CAPACITY: usize = 32;

/// Data-Out FIFO capacity in 32-bit words (64 words holds up to a full 48-word
/// 24-bit 8×8 sub-block or two 32-word 15-bit 8×8 sub-blocks).
pub const DATA_OUT_FIFO_CAPACITY: usize = 64;

/// [PSX-SPX] lists a maximum MDEC block size of `0x20` words in request mode (`SyncMode=1`).
///
/// [PSX-SPX]: https://psx-spx.consoledev.net/dmachannels/#1f801084hn10h-d_bcr-dma-block-control-channel-06-rw
const MAX_DMA_BLOCK_WORDS: usize = 32;

/// Fixed-capacity ring buffer of `u32` words (zero heap allocation).
#[derive(Debug, Clone)]
struct WordFifo<const N: usize> {
    buf: [u32; N],
    head: usize,
    len: usize,
}

impl<const N: usize> WordFifo<N> {
    const fn new() -> Self {
        Self {
            buf: [0; N],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    #[inline]
    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    const fn is_full(&self) -> bool {
        self.len == N
    }

    #[inline]
    const fn free_space(&self) -> usize {
        N - self.len
    }

    #[inline]
    fn push(&mut self, word: u32) -> bool {
        if self.len == N {
            return false;
        }
        let tail = (self.head + self.len) % N;
        self.buf[tail] = word;
        self.len += 1;
        true
    }

    /// Bulk-pushes a slice of words using at most two contiguous copies.
    #[inline]
    fn push_slice(&mut self, words: &[u32]) {
        debug_assert!(words.len() <= self.free_space());
        let tail = (self.head + self.len) % N;
        let first = words.len().min(N - tail);
        self.buf[tail..tail + first].copy_from_slice(&words[..first]);
        let rem = words.len() - first;
        if rem > 0 {
            self.buf[..rem].copy_from_slice(&words[first..]);
        }
        self.len += words.len();
    }

    #[inline]
    fn pop(&mut self) -> Option<u32> {
        if self.len == 0 {
            return None;
        }
        let w = self.buf[self.head];
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(w)
    }

    /// Bulk-pops up to `dst.len()` words using at most two contiguous copies.
    #[inline]
    fn pop_into(&mut self, dst: &mut [u32]) -> usize {
        let count = self.len.min(dst.len());
        let first = count.min(N - self.head);
        dst[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let rem = count - first;
        if rem > 0 {
            dst[first..count].copy_from_slice(&self.buf[..rem]);
        }
        self.head = (self.head + count) % N;
        self.len -= count;
        count
    }
}

/// Active MDEC command state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveCommand {
    Idle,
    DecodeMacroblock,
    // The RLE coefficients are complete. Keep them until the tile fits in Data-Out.
    OutputPending,
    SetQuantTable { color: bool, index: usize },
    SetScaleTable { index: usize },
}

/// Hardware-faithful PS1 MDEC device.
///
/// Matches retail PS1 silicon behavior for `MDEC0` (`0x1F801820`) and `MDEC1`
/// (`0x1F801824`), including 8×8 sub-block streaming output for 15-bit/24-bit
/// color modes and 8×8 mono output for 4-bit/8-bit modes.
#[derive(Debug, Clone)]
pub struct MdecDevice {
    // Loaded tables (preserved across MDECCTRL reset, matching hardware).
    quant_luma: [u8; 64],
    quant_chroma: [u8; 64],
    scale_table: [i16; 64],
    is_default_scale: bool,

    // Control / status flags.
    dma_in_enable: bool,
    dma_out_enable: bool,
    output_depth: HardwareDepth,
    output_signed: bool,
    set_bit15: bool,

    // Active command tracking.
    active_cmd: ActiveCommand,
    after_reset: bool,
    words_remaining: u32,
    current_block: BlockId,
    status_block: BlockId,

    // Hardware FIFOs.
    in_fifo: WordFifo<DATA_IN_FIFO_CAPACITY>,
    out_fifo: WordFifo<DATA_OUT_FIFO_CAPACITY>,

    // Halfword unpacking state for in_fifo -> RLE decoder.
    pending_hi_halfword: Option<u16>,

    // Block decode pipeline state.
    rle: RleBlockDecoder,
    cr_block: [i16; 64],
    cb_block: [i16; 64],
    y_block: [i16; 64],
}

impl Default for MdecDevice {
    fn default() -> Self {
        Self::new()
    }
}

impl MdecDevice {
    /// Creates a new [`MdecDevice`] in its power-on / reset state, preloaded
    /// with the standard PS1 quantization and IDCT scale tables.
    #[must_use]
    pub fn new() -> Self {
        Self {
            quant_luma: DEFAULT_QUANT_LUMA,
            quant_chroma: DEFAULT_QUANT_CHROMA,
            scale_table: DEFAULT_SCALE_TABLE,
            is_default_scale: true,
            dma_in_enable: false,
            dma_out_enable: false,
            output_depth: HardwareDepth::Bit4,
            output_signed: false,
            set_bit15: false,
            active_cmd: ActiveCommand::Idle,
            after_reset: true,
            words_remaining: 0,
            current_block: BlockId::Cr,
            status_block: BlockId::Cr,
            in_fifo: WordFifo::new(),
            out_fifo: WordFifo::new(),
            pending_hi_halfword: None,
            rle: RleBlockDecoder::new(),
            cr_block: [0; 64],
            cb_block: [0; 64],
            y_block: [0; 64],
        }
    }

    /// Performs a hardware reset (equivalent to writing `CTRL_RESET` to `MDEC1`).
    ///
    /// Aborts any active command, clears both FIFOs, disables DMA requests,
    /// and resets `MDECSTAT` to `0x8004_0000`. Quantization and scale tables
    /// are preserved, matching PS1 hardware.
    pub fn reset(&mut self) {
        self.dma_in_enable = false;
        self.dma_out_enable = false;
        self.output_depth = HardwareDepth::Bit4;
        self.output_signed = false;
        self.set_bit15 = false;
        self.active_cmd = ActiveCommand::Idle;
        self.after_reset = true;
        self.words_remaining = 0;
        self.current_block = BlockId::Cr;
        self.status_block = BlockId::Cr;
        self.in_fifo.clear();
        self.out_fifo.clear();
        self.pending_hi_halfword = None;
        self.rle.reset();
    }

    /// Returns the currently loaded luminance quantization table (zig-zag order).
    #[must_use]
    pub const fn quant_luma(&self) -> &[u8; 64] {
        &self.quant_luma
    }

    /// Returns the currently loaded chrominance quantization table (zig-zag order).
    #[must_use]
    pub const fn quant_chroma(&self) -> &[u8; 64] {
        &self.quant_chroma
    }

    /// Returns the currently loaded 64×`i16` IDCT scale table.
    #[must_use]
    pub const fn scale_table(&self) -> &[i16; 64] {
        &self.scale_table
    }

    /// Writes to `MDEC1` (`0x1F801824` — `MDECCTRL`).
    pub fn write_control(&mut self, value: u32) {
        if (value & CTRL_RESET) != 0 {
            self.reset();
        }
        self.dma_in_enable = (value & CTRL_ENABLE_DMA_IN) != 0;
        self.dma_out_enable = (value & CTRL_ENABLE_DMA_OUT) != 0;
    }

    /// Reads `MDEC1` (`0x1F801824` — `MDECSTAT`).
    #[must_use]
    pub fn read_status(&self) -> u32 {
        let mut stat = 0u32;

        if self.out_fifo.is_empty() {
            stat |= STAT_DATA_OUT_FIFO_EMPTY;
        }
        if self.in_fifo.is_full() {
            stat |= STAT_DATA_IN_FIFO_FULL;
        }
        if self.is_cmd_busy() {
            stat |= STAT_CMD_BUSY;
        }
        if self.dma_in_ready() {
            stat |= STAT_DATA_IN_REQ;
        }
        if self.dma_out_ready() {
            stat |= STAT_DATA_OUT_REQ;
        }

        stat |= self.output_depth.as_bits() << STAT_OUTPUT_DEPTH_SHIFT;
        if self.output_signed {
            stat |= STAT_OUTPUT_SIGNED;
        }
        if self.set_bit15 {
            stat |= STAT_SET_BIT15;
        }
        let reported_block = if self.active_cmd == ActiveCommand::Idle {
            BlockId::Cr
        } else {
            self.status_block
        };
        stat |= reported_block.as_bits() << STAT_CURRENT_BLOCK_SHIFT;

        let rem = if self.words_remaining == 0 {
            if self.after_reset {
                0
            } else {
                0xFFFF
            }
        } else {
            (self.words_remaining - 1) & STAT_REMAINING_MASK
        };
        stat |= rem;

        stat
    }

    /// Returns `true` if a command is currently executing or decoded output
    /// remains unread in the Data-Out FIFO.
    #[must_use]
    #[inline]
    pub fn is_cmd_busy(&self) -> bool {
        self.active_cmd != ActiveCommand::Idle || !self.out_fifo.is_empty()
    }

    /// Returns `true` when DMA0 (MDECin) request is asserted.
    #[must_use]
    #[inline]
    pub fn dma_in_ready(&self) -> bool {
        self.dma_in_ready_for(1)
    }

    /// Returns whether DMA0 can write a whole block of `words` 32-bit words
    /// without waiting for the decoder to consume any more input.
    #[must_use]
    #[inline]
    pub fn dma_in_ready_for(&self, words: usize) -> bool {
        self.dma_in_enable
            && words != 0
            && words <= self.words_remaining as usize
            && words <= self.in_fifo.free_space()
    }

    /// Returns `true` when DMA1 (MDECout) request is asserted.
    #[must_use]
    #[inline]
    pub fn dma_out_ready(&self) -> bool {
        self.dma_out_ready_for(1)
    }

    /// Returns whether DMA1 can read `words` 32-bit words without further input.
    /// Reading the FIFO makes room for a pending tile during the transfer.
    #[must_use]
    #[inline]
    pub fn dma_out_ready_for(&self, words: usize) -> bool {
        let mut available = self.out_fifo.len;
        if self.active_cmd == ActiveCommand::OutputPending {
            available += self.words_per_output_block();
        }
        self.dma_out_enable && words != 0 && words <= available
    }

    /// Writes a 32-bit command or parameter word to `MDEC0` (`0x1F801820`).
    pub fn write_command(&mut self, word: u32) {
        if self.active_cmd == ActiveCommand::Idle && self.out_fifo.is_empty() {
            self.start_command(word);
            return;
        }

        match self.active_cmd {
            ActiveCommand::Idle => {
                // Command finished input, only draining output FIFO; ignore stray writes.
            }
            ActiveCommand::SetQuantTable { color, mut index } => {
                let bytes = word.to_le_bytes();
                for &b in &bytes {
                    if index < 64 {
                        self.quant_luma[index] = b;
                    } else if color && index < 128 {
                        self.quant_chroma[index - 64] = b;
                    }
                    index += 1;
                }
                self.words_remaining = self.words_remaining.saturating_sub(1);
                if self.words_remaining == 0 {
                    self.active_cmd = ActiveCommand::Idle;
                } else {
                    self.active_cmd = ActiveCommand::SetQuantTable { color, index };
                }
            }
            ActiveCommand::SetScaleTable { mut index } => {
                let lo = (word & 0xFFFF) as i16;
                let hi = (word >> 16) as i16;
                if index < 64 {
                    self.scale_table[index] = lo;
                    index += 1;
                }
                if index < 64 {
                    self.scale_table[index] = hi;
                    index += 1;
                }
                self.words_remaining = self.words_remaining.saturating_sub(1);
                if self.words_remaining == 0 {
                    self.is_default_scale = self.scale_table == DEFAULT_SCALE_TABLE;
                    self.active_cmd = ActiveCommand::Idle;
                } else {
                    self.active_cmd = ActiveCommand::SetScaleTable { index };
                }
            }
            ActiveCommand::DecodeMacroblock | ActiveCommand::OutputPending => {
                if self.words_remaining == 0 {
                    return;
                }
                if self.in_fifo.push(word) {
                    self.words_remaining -= 1;
                }
                self.step_decode();
            }
        }
    }

    /// Reads one 32-bit decoded data word from `MDEC0` (`0x1F801820`).
    ///
    /// Returns `0` if the Data-Out FIFO is empty.
    pub fn read_data(&mut self) -> u32 {
        let word = self.out_fifo.pop().unwrap_or(0);
        self.step_decode();
        word
    }

    /// Feeds up to `words.len()` parameter words via DMA0 (MDECin), stopping
    /// if the Data-In FIFO becomes full or the command no longer accepts input.
    ///
    /// Returns the number of words consumed.
    pub fn dma_in(&mut self, words: &[u32]) -> usize {
        if !matches!(
            self.active_cmd,
            ActiveCommand::DecodeMacroblock | ActiveCommand::OutputPending
        ) {
            let mut written = 0;
            for &w in words {
                if self.words_remaining == 0 || self.in_fifo.is_full() {
                    break;
                }
                self.write_command(w);
                written += 1;
            }
            return written;
        }

        let mut written = 0;
        while written < words.len() && self.words_remaining > 0 && !self.in_fifo.is_full() {
            let batch = (words.len() - written)
                .min(self.words_remaining as usize)
                .min(self.in_fifo.free_space());
            self.in_fifo.push_slice(&words[written..written + batch]);
            self.words_remaining -= batch as u32;
            written += batch;
            self.step_decode();
        }

        written
    }

    /// Reads one decoded DMA1 word as `(word, byte_offset)`, or `None` if empty.
    /// Add the signed offset to the channel's linear address for this write only.
    /// Color tiles are interleaved by row in RAM. Monochrome output is linear.
    pub fn dma_out_word(&mut self) -> Option<(u32, i32)> {
        if self.out_fifo.is_empty() {
            return None;
        }
        let byte_offset = if self.output_depth.is_mono() {
            0
        } else {
            let tile_words = self.words_per_output_block() as i32;
            // The decoder enqueues whole tiles. If the next tile is on the
            // right, the FIFO tail is halfway through a left/right pair.
            let tail = match self.current_block {
                BlockId::Y2 | BlockId::Y4 => tile_words,
                _ => 0,
            };
            let word = (tail - self.out_fifo.len as i32).rem_euclid(2 * tile_words);
            let row_words = tile_words / 8;
            let row = word / row_words;
            let raster_row = (row % 8) * 2 + row / 8;
            (raster_row - row) * row_words * 4
        };
        Some((self.read_data(), byte_offset))
    }

    /// Reads up to `out.len()` decoded words via DMA1 (MDECout), stopping when
    /// the Data-Out FIFO becomes empty.
    ///
    /// Returns the number of words written into `out` in FIFO order.
    /// Use [`Self::dma_out_word`] for each word's DMA1 byte offset.
    pub fn dma_out(&mut self, out: &mut [u32]) -> usize {
        let mut read = 0;
        while read < out.len() && !self.out_fifo.is_empty() {
            read += self.out_fifo.pop_into(&mut out[read..]);
            self.step_decode();
        }
        read
    }

    /// Starts a new command written to `MDEC0`.
    fn start_command(&mut self, word: u32) {
        self.after_reset = false;
        // All commands latch depth/signed/stp from bits 28..25 into MDECSTAT bits 26..23.
        self.output_depth = HardwareDepth::from_bits(word >> CMD_DEPTH_SHIFT);
        self.output_signed = (word & CMD_SIGNED_BIT) != 0;
        self.set_bit15 = (word & CMD_SET_BIT15_BIT) != 0;

        match CommandOpcode::from_word(word) {
            CommandOpcode::DecodeMacroblock => {
                let count = word & 0xFFFF;
                self.words_remaining = if count == 0 { 0x1_0000 } else { count };
                self.active_cmd = ActiveCommand::DecodeMacroblock;
                self.current_block = BlockId::Cr;
                self.status_block = BlockId::Cr;
                self.in_fifo.clear();
                self.out_fifo.clear();
                self.pending_hi_halfword = None;
                self.rle.reset();
            }
            CommandOpcode::SetQuantTable => {
                let color = (word & CMD_QUANT_COLOR_BIT) != 0;
                self.words_remaining = if color { 32 } else { 16 };
                self.active_cmd = ActiveCommand::SetQuantTable { color, index: 0 };
            }
            CommandOpcode::SetScaleTable => {
                self.words_remaining = 32;
                self.active_cmd = ActiveCommand::SetScaleTable { index: 0 };
            }
            CommandOpcode::Nop0
            | CommandOpcode::Nop4
            | CommandOpcode::Nop5
            | CommandOpcode::Nop6
            | CommandOpcode::Nop7 => {
                self.words_remaining = 0;
                self.active_cmd = ActiveCommand::Idle;
            }
        }
    }

    /// Number of 32-bit output words produced by one completed output block.
    #[inline]
    const fn words_per_output_block(&self) -> usize {
        match self.output_depth {
            HardwareDepth::Bit4 => 8,
            HardwareDepth::Bit8 => 16,
            HardwareDepth::Bit15 => 32,
            HardwareDepth::Bit24 => 48,
        }
    }

    /// Advances the internal RLE -> IDCT -> Color pipeline as far as available
    /// input halfwords and output FIFO capacity allow.
    fn step_decode(&mut self) {
        loop {
            let chroma = !self.output_depth.is_mono()
                && matches!(self.current_block, BlockId::Cr | BlockId::Cb);
            let blocked = !chroma && self.out_fifo.free_space() < self.words_per_output_block();
            match self.active_cmd {
                ActiveCommand::DecodeMacroblock => {
                    // Only decode ahead if DMA1 might need part of the next tile.
                    if blocked && self.out_fifo.len >= MAX_DMA_BLOCK_WORDS {
                        break;
                    }
                    let Some(hw) = self.pop_in_halfword() else {
                        break;
                    };
                    let qt = if chroma {
                        &self.quant_chroma
                    } else {
                        &self.quant_luma
                    };
                    if !self.rle.push_halfword(hw, qt) {
                        continue;
                    }
                }
                ActiveCommand::OutputPending => {}
                _ => return,
            }
            if blocked {
                self.active_cmd = ActiveCommand::OutputPending;
                return;
            }
            self.finish_current_block();
            self.active_cmd = ActiveCommand::DecodeMacroblock;
        }
        if self.words_remaining == 0
            && self.in_fifo.is_empty()
            && self.pending_hi_halfword.is_none()
        {
            self.active_cmd = ActiveCommand::Idle;
        }
    }

    #[inline]
    fn pop_in_halfword(&mut self) -> Option<u16> {
        if let Some(hi) = self.pending_hi_halfword.take() {
            return Some(hi);
        }
        let word = self.in_fifo.pop()?;
        let lo = (word & 0xFFFF) as u16;
        let hi = (word >> 16) as u16;
        self.pending_hi_halfword = Some(hi);
        Some(lo)
    }

    #[inline(always)]
    fn run_idct_to(
        is_default_scale: bool,
        scale_table: &[i16; 64],
        rle: &RleBlockDecoder,
        dst: &mut [i16; 64],
    ) {
        if is_default_scale {
            idct_2d_default_with_ac(rle.coeffs(), rle.has_ac(), dst);
        } else {
            idct_2d_general_with_ac(rle.coeffs(), scale_table, rle.has_ac(), dst);
        }
    }

    fn finish_current_block(&mut self) {
        match self.output_depth {
            HardwareDepth::Bit4 => {
                Self::run_idct_to(
                    self.is_default_scale,
                    &self.scale_table,
                    &self.rle,
                    &mut self.y_block,
                );
                let mut bytes = [0u8; 32];
                convert_mono_4bit(&self.y_block, self.output_signed, &mut bytes);
                let mut words = [0u32; 8];
                for (dst, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
                    *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                self.out_fifo.push_slice(&words);
                self.current_block = BlockId::Cr;
            }
            HardwareDepth::Bit8 => {
                Self::run_idct_to(
                    self.is_default_scale,
                    &self.scale_table,
                    &self.rle,
                    &mut self.y_block,
                );
                let mut bytes = [0u8; 64];
                convert_mono_8bit(&self.y_block, self.output_signed, &mut bytes);
                let mut words = [0u32; 16];
                for (dst, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
                    *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                self.out_fifo.push_slice(&words);
                self.current_block = BlockId::Cr;
            }
            HardwareDepth::Bit15 | HardwareDepth::Bit24 => match self.current_block {
                BlockId::Cr => {
                    Self::run_idct_to(
                        self.is_default_scale,
                        &self.scale_table,
                        &self.rle,
                        &mut self.cr_block,
                    );
                    self.current_block = BlockId::Cb;
                }
                BlockId::Cb => {
                    Self::run_idct_to(
                        self.is_default_scale,
                        &self.scale_table,
                        &self.rle,
                        &mut self.cb_block,
                    );
                    self.current_block = BlockId::Y1;
                }
                BlockId::Y1 => {
                    self.emit_color_subblock(0, 0);
                    self.current_block = BlockId::Y2;
                    self.status_block = BlockId::Y2;
                }
                BlockId::Y2 => {
                    self.emit_color_subblock(4, 0);
                    self.current_block = BlockId::Y3;
                    self.status_block = BlockId::Y3;
                }
                BlockId::Y3 => {
                    self.emit_color_subblock(0, 4);
                    self.current_block = BlockId::Y4;
                    self.status_block = BlockId::Y4;
                }
                BlockId::Y4 => {
                    self.emit_color_subblock(4, 4);
                    self.current_block = BlockId::Cr;
                    self.status_block = BlockId::Y1;
                }
            },
        }
    }

    fn emit_color_subblock(&mut self, quad_x: usize, quad_y: usize) {
        Self::run_idct_to(
            self.is_default_scale,
            &self.scale_table,
            &self.rle,
            &mut self.y_block,
        );
        match self.output_depth {
            HardwareDepth::Bit15 => {
                let mut pixels = [0u16; 64];
                convert_subblock_rgb15(
                    &self.y_block,
                    &self.cr_block,
                    &self.cb_block,
                    quad_x,
                    quad_y,
                    self.output_signed,
                    self.set_bit15,
                    &mut pixels,
                );
                let mut words = [0u32; 32];
                for (dst, pair) in words.iter_mut().zip(pixels.chunks_exact(2)) {
                    *dst = u32::from(pair[0]) | (u32::from(pair[1]) << 16);
                }
                self.out_fifo.push_slice(&words);
            }
            HardwareDepth::Bit24 => {
                let mut bytes = [0u8; 192];
                convert_subblock_rgb24(
                    &self.y_block,
                    &self.cr_block,
                    &self.cb_block,
                    quad_x,
                    quad_y,
                    self.output_signed,
                    &mut bytes,
                );
                let mut words = [0u32; 48];
                for (dst, chunk) in words.iter_mut().zip(bytes.chunks_exact(4)) {
                    *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                self.out_fifo.push_slice(&words);
            }
            HardwareDepth::Bit4 | HardwareDepth::Bit8 => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registers::{CMD_OPCODE_SHIFT, STAT_RESET_VALUE};
    use crate::rle::EOB_HALFWORD;

    #[test]
    fn rgb24_dma_reads_across_tile_boundaries() {
        // Five macroblocks plus padding fit in one DMA0 burst. Each Y tile
        // has a different grey level so dropped or repeated words are visible.
        let eob = u32::from(EOB_HALFWORD) << 16;
        let mut input = [eob | u32::from(EOB_HALFWORD); 32];
        let mut dc = 0;
        for mb in input.chunks_exact_mut(6) {
            mb[..2].fill(eob); // Cr = Cb = 0
            for y in &mut mb[2..] {
                *y = eob | dc;
                dc += 4;
            }
        }

        let mut dev = MdecDevice::new();
        dev.write_control(CTRL_ENABLE_DMA_IN | CTRL_ENABLE_DMA_OUT);
        dev.write_command(
            (1 << CMD_OPCODE_SHIFT)
                | (HardwareDepth::Bit24.as_bits() << CMD_DEPTH_SHIFT)
                | input.len() as u32,
        );
        assert_eq!(dev.dma_in(&input), input.len());

        // The first read leaves 18 words in the FIFO and only 46 free slots.
        // The next 30-word burst must still be able to start.
        let mut output = [0; 20 * 48];
        for burst in output.chunks_exact_mut(30) {
            assert!(dev.dma_out_ready_for(burst.len()));
            assert_eq!(dev.dma_out(burst), burst.len());
        }
        assert!(!dev.is_cmd_busy());
        for (i, tile) in output.chunks_exact(48).enumerate() {
            let grey = 128 + i as u8;
            assert_eq!(tile, &[u32::from_le_bytes([grey; 4]); 48]);
        }
    }

    #[test]
    fn mdecstat_remaining_distinguishes_reset_from_completed_bit4_decode() {
        let mut dev = MdecDevice::new();
        assert_eq!(dev.read_status(), STAT_RESET_VALUE);
        assert_eq!(dev.read_status() & STAT_REMAINING_MASK, 0);

        // Run a Bit4, unsigned, non-DMA MDEC(1) decode of 1 word (DC=0, EOB).
        let word = u32::from(EOB_HALFWORD) << 16;
        dev.write_command((1 << CMD_OPCODE_SHIFT) | 1);
        dev.write_command(word);
        for _ in 0..8 {
            let _ = dev.read_data();
        }

        // Completed decode must report 0xFFFF in remaining field (even in Bit4 unsigned non-DMA).
        let stat = dev.read_status();
        assert_eq!(stat & STAT_CMD_BUSY, 0);
        assert_eq!(stat & STAT_DATA_OUT_FIFO_EMPTY, STAT_DATA_OUT_FIFO_EMPTY);
        assert_eq!(stat & STAT_REMAINING_MASK, 0xFFFF);

        // Hardware reset returns remaining field to 0x0000.
        dev.reset();
        assert_eq!(dev.read_status(), STAT_RESET_VALUE);
    }
}
