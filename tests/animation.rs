//! Public-domain spinner by Ajaxload, https://commons.wikimedia.org/wiki/File:Ajax-loader.gif
//! The 12 frames were composited over white and encoded as 32x32 BS v2 at q_scale 1.
//! To regenerate the independent luma reference, run in tests/data/spinner/
//! ```text
//! ffmpeg -f image2 -c:v mdec -video_size 32x32 -i '%02d.bs' -vf extractplanes=y -pix_fmt gray -f rawvideo ffmpeg.gray
//! ```

#![cfg(feature = "alloc")]

use libmdec::registers::{
    CMD_DEPTH_SHIFT, CMD_OPCODE_SHIFT, CTRL_ENABLE_DMA_IN, CTRL_ENABLE_DMA_OUT,
};
use libmdec::rle::EOB_HALFWORD;
use libmdec::{vlc_to_rle, AcCodebook, DcCoding, Decoder, HardwareDepth, MdecDevice, OutputDepth};

const WIDTH: usize = 32;
const HEIGHT: usize = 32;
const MACROBLOCK_SIZE: usize = 16;
const RGB_BYTES: usize = WIDTH * HEIGHT * 3;
const REFERENCE: &[u8; 12 * WIDTH * HEIGHT] = include_bytes!("data/spinner/ffmpeg.gray");

#[test]
fn rgb24_spinner_across_dma_bursts() {
    let decoder = Decoder::new(OutputDepth::Bit24);
    let mut dev = MdecDevice::new();
    dev.write_control(CTRL_ENABLE_DMA_IN | CTRL_ENABLE_DMA_OUT);

    for (frame, reference) in REFERENCE.chunks_exact(WIDTH * HEIGHT).enumerate() {
        let bs = std::fs::read(format!("tests/data/spinner/{frame:02}.bs")).unwrap();
        let words = u16::from_le_bytes([bs[0], bs[1]]) as usize;
        let q = u16::from_le_bytes([bs[4], bs[5]]);
        let payload = &bs[8..];

        let mut rgb = [0; RGB_BYTES];
        decoder
            .decode_bs_frame(payload, WIDTH, HEIGHT, q, DcCoding::FixedLength, &mut rgb)
            .unwrap();
        // FFmpeg and MDEC round coefficients differently. All three channels
        // should be within three levels of the reference for this grey clip.
        for (i, (pixel, &y)) in rgb.chunks_exact(3).zip(reference).enumerate() {
            assert!(
                pixel.iter().all(|c| c.abs_diff(y) <= 3),
                "frame {frame}, pixel {i}: {pixel:?} vs FFmpeg {y}"
            );
        }

        let mut rle = Vec::new();
        vlc_to_rle(
            payload,
            q,
            DcCoding::FixedLength,
            AcCodebook::standard(),
            (WIDTH / MACROBLOCK_SIZE) * (HEIGHT / MACROBLOCK_SIZE),
            &mut rle,
        )
        .unwrap();
        assert!(rle.len() <= words * 2);
        rle.resize(words * 2, EOB_HALFWORD);
        let input: Vec<_> = rle
            .chunks_exact(2)
            .map(|pair| u32::from(pair[0]) | (u32::from(pair[1]) << 16))
            .collect();

        for burst in [24, 30, 32] {
            // DMA1 fills vertical strips, each one macroblock wide.
            let strips = decode_dma(&mut dev, &input, burst);
            for (i, row) in strips.chunks_exact(MACROBLOCK_SIZE * 3).enumerate() {
                let x = i / HEIGHT * MACROBLOCK_SIZE;
                let y = i % HEIGHT;
                let start = (y * WIDTH + x) * 3;
                assert_eq!(
                    row,
                    &rgb[start..start + row.len()],
                    "frame {frame}, DMA1 burst {burst}, row at ({x}, {y})"
                );
            }
        }
    }
}

fn decode_dma(dev: &mut MdecDevice, input: &[u32], burst: usize) -> [u8; RGB_BYTES] {
    dev.write_command(
        (1 << CMD_OPCODE_SHIFT)
            | (HardwareDepth::Bit24.as_bits() << CMD_DEPTH_SHIFT)
            | input.len() as u32,
    );

    let mut blocks = input.chunks(32);
    let mut strips = [0; RGB_BYTES];
    for start in (0..RGB_BYTES / 4).step_by(burst) {
        let count = burst.min(RGB_BYTES / 4 - start);
        while !dev.dma_out_ready_for(count) {
            let block = blocks.next().expect("MDEC requested extra input");
            assert!(
                dev.dma_in_ready_for(block.len()),
                "stalled at word {start}, DMA1 burst {burst}"
            );
            assert_eq!(dev.dma_in(block), block.len());
        }
        for i in start..start + count {
            let (word, offset) = dev.dma_out_word().expect("short DMA1 burst");
            let dst = (i * 4).checked_add_signed(offset as isize).unwrap();
            strips[dst..dst + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    assert!(blocks.next().is_none());
    assert!(!dev.is_cmd_busy());
    strips
}
