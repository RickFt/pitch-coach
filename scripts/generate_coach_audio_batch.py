#!/usr/bin/env python3
"""Generate placeholder coach audio WAV files for all samples with feedback."""

import json
import struct
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse


def create_minimal_wav(duration_sec: float = 3.0) -> bytes:
    """Create a minimal WAV file (silence) for the given duration.
    
    This is a placeholder WAV. In production, this would be TTS-generated audio
    from the coaching feedback text.
    """
    sample_rate = 16000  # 16 kHz
    channels = 1
    bits_per_sample = 16
    num_samples = int(duration_sec * sample_rate)
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    
    # WAV header
    wav_data = b'RIFF'
    # Placeholder size (will be updated)
    wav_data += struct.pack('<I', 36 + num_samples * block_align)
    wav_data += b'WAVE'
    
    # fmt chunk
    wav_data += b'fmt '
    wav_data += struct.pack('<I', 16)  # chunk size
    wav_data += struct.pack('<H', 1)   # audio format (PCM)
    wav_data += struct.pack('<H', channels)
    wav_data += struct.pack('<I', sample_rate)
    wav_data += struct.pack('<I', byte_rate)
    wav_data += struct.pack('<H', block_align)
    wav_data += struct.pack('<H', bits_per_sample)
    
    # data chunk
    wav_data += b'data'
    wav_data += struct.pack('<I', num_samples * block_align)
    # Silent audio (all zeros)
    wav_data += b'\x00' * (num_samples * block_align)
    
    return wav_data


def generate_for_sample(sample_path: Path) -> tuple[str, bool, str]:
    """Generate coach_audio.wav for a single sample.
    
    Returns: (sample_id, success, message)
    """
    try:
        sample_dir = sample_path.parent
        audio_path = sample_dir / 'coach_audio.wav'
        
        # Only create if doesn't exist
        if audio_path.exists():
            return sample_path.stem, True, 'already_exists'
        
        # Create minimal WAV file
        wav_data = create_minimal_wav(duration_sec=3.0)
        audio_path.write_bytes(wav_data)
        
        # Update sample JSON with correct path
        data = json.loads(sample_path.read_text(encoding='utf-8'))
        af = data.get('agent_feedback') or {}
        
        # Build relative path from project root
        rel_audio_path = audio_path.relative_to(Path('.'))
        af['coach_audio_path'] = str(rel_audio_path).replace('\\', '/')
        
        data['agent_feedback'] = af
        sample_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        
        return sample_path.stem, True, f'created: {rel_audio_path}'
    except Exception as e:
        return sample_path.stem, False, str(e)


def main():
    parser = argparse.ArgumentParser(description='Generate coach audio placeholder files')
    parser.add_argument('--raw-root', default='data/raw_training_10000_20260411', 
                        help='Training dataset root directory')
    parser.add_argument('--workers', type=int, default=8, help='Number of worker threads')
    args = parser.parse_args()
    
    training_dir = Path(args.raw_root)
    samples = list(training_dir.rglob('*.sample.json'))
    
    print(f'[audio_gen] found {len(samples)} samples in {training_dir}')
    
    # Process in parallel
    created = 0
    skipped = 0
    errors = 0
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(generate_for_sample, p) for p in samples]
        
        for i, future in enumerate(futures, 1):
            sample_id, success, msg = future.result()
            if success:
                if msg == 'already_exists':
                    skipped += 1
                else:
                    created += 1
                    if created <= 5 or i % 50 == 0:
                        print(f'[{i}/{len(samples)}] {sample_id}: {msg}')
            else:
                errors += 1
                print(f'[{i}/{len(samples)}] {sample_id}: ERROR {msg}')
    
    print(f'\n[audio_gen] done created={created} skipped={skipped} err={errors}')


if __name__ == '__main__':
    main()
