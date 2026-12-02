#!/usr/bin/env python3
"""
generate_coach_avatar.py — Generate realistic AI coach face with Stable Diffusion
"""
from pathlib import Path
import torch

def generate_realistic_coach_face(output_path: Path, seed: int = 42, use_turbo: bool = True):
    """Generate a realistic professional headshot of a male business coach."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("🎬 Generating realistic AI coach face with Stable Diffusion...")
    print("   (First run: downloading model ~2-4GB, may take 5-15 minutes)")
    
    try:
        from diffusers import StableDiffusionPipeline, AutoPipelineForText2Image
    except ImportError:
        print("ERROR: diffusers not installed")
        return False
    
    # Use CPU to avoid CUDA issues
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Device: {device}")
    
    # Use turbo model for faster generation (fewer steps needed)
    try:
        if use_turbo:
            model_id = "stabilityai/sd-turbo"  # Fast turbo model: ~1 second per image
            print(f"   Model: {model_id} (turbo, optimized for speed)")
        else:
            model_id = "runwayml/stable-diffusion-v1-5"  # Standard model
            print(f"   Model: {model_id} (standard quality)")
        
        print(f"   Loading model...")
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        )
        pipe = pipe.to(device)
        
    except Exception as e:
        print(f"   Turbo model failed ({e}), falling back to standard...")
        model_id = "runwayml/stable-diffusion-v1-5"
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
        )
        pipe = pipe.to(device)
    
    # Professional coach headshot prompt
    prompt = (
        "Professional high-quality headshot of a confident male business coach, "
        "wearing dark blazer and white shirt, friendly smile, direct eye contact, "
        "studio lighting with clean white background, realistic detailed face, "
        "8k photography quality, modern professional appearance, charismatic expression"
    )
    
    negative_prompt = (
        "cartoon, anime, illustration, drawing, painting, sketch, blurry, low quality, "
        "deformed, ugly, distorted face, multiple heads, beard, sunglasses, hat, filters"
    )
    
    print(f"   Prompt: Professional male business coach headshot")
    print("   Generating image (typically 30 seconds to 3 minutes on CPU)...")
    
    try:
        # Use fewer steps for turbo, more for standard
        num_steps = 4 if use_turbo else 30
        
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_steps,
            guidance_scale=7.5 if not use_turbo else 0.0,  # Turbo doesn't use guidance
            height=720,
            width=720,
            generator=torch.Generator(device=device).manual_seed(seed),
        ).images[0]
        
        image.save(str(output_path))
        print(f"✅ Coach face saved: {output_path}")
        print(f"   Size: {image.size}")
        
        return True
    except Exception as e:
        print(f"❌ Generation failed: {e}")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate realistic AI coach avatar")
    parser.add_argument("--output", default="data/assets/coach_face_realistic.png",
                        help="Output path for generated face image")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--no-turbo", action="store_true", help="Use standard model (slower, better quality)")
    args = parser.parse_args()
    
    success = generate_realistic_coach_face(Path(args.output), seed=args.seed, use_turbo=not args.no_turbo)
    exit(0 if success else 1)
