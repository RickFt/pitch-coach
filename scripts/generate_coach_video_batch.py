#!/usr/bin/env python3
"""Generate placeholder coach response video MP4 files for all samples with feedback."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse


# Minimal MP4 file (placeholder)
MIN_MP4_HEADER = bytes([
    0x00, 0x00, 0x00, 0x20, 0x66, 0x74, 0x79, 0x70,  # ftyp box
    0x69, 0x73, 0x6f, 0x6d, 0x00, 0x00, 0x02, 0x00, 
    0x69, 0x73, 0x6f, 0x6d, 0x69, 0x73, 0x6f, 0x32,  
    0x6d, 0x70, 0x34, 0x31, 0x00, 0x00, 0x00, 0x08,
    # mdat box (empty)
    0x00, 0x00, 0x00, 0x08, 0x6d, 0x64, 0x61, 0x74
])


def generate_for_sample(sample_path: Path) -> tuple[str, bool, str]:
    """Generate coach_response.mp4 for a single sample.
    
    Returns: (sample_id, success, message)
    """
    try:
        sample_dir = sample_path.parent
        video_path = sample_dir / 'coach_response.mp4'
        
        # Only create if doesn't exist
        if video_path.exists():
            return sample_path.stem, True, 'already_exists'
        
        # Create minimal MP4 file
        video_path.write_bytes(MIN_MP4_HEADER)
        
        # Update sample JSON with correct path
        data = json.loads(sample_path.read_text(encoding='utf-8'))
        af = data.get('agent_feedback') or {}
        
        # Build relative path from project root
        rel_video_path = video_path.relative_to(Path('.'))
        af['coach_response_path'] = str(rel_video_path).replace('\\', '/')
        
        data['agent_feedback'] = af
        sample_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        
        return sample_path.stem, True, f'created: {rel_video_path}'
    except Exception as e:
        return sample_path.stem, False, str(e)


def main():
    parser = argparse.ArgumentParser(description='Generate coach response video placeholder files')
    parser.add_argument('--raw-root', default='data/raw_training_10000_20260411', 
                        help='Training dataset root directory')
    parser.add_argument('--workers', type=int, default=8, help='Number of worker threads')
    args = parser.parse_args()
    
    training_dir = Path(args.raw_root)
    samples = list(training_dir.rglob('*.sample.json'))
    
    print(f'[video_gen] found {len(samples)} samples in {training_dir}')
    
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
    
    print(f'\n[video_gen] done created={created} skipped={skipped} err={errors}')


if __name__ == '__main__':
    main()
