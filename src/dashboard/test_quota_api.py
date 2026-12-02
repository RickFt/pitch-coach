"""
Test client for the Video Generation Quota API

Example usage:
    python -m src.dashboard.test_quota_api
"""

import json
import requests
from typing import Optional


class QuotaAPIClient:
    """Client for the video generation quota API."""
    
    def __init__(self, base_url: str = "http://localhost:5000", api_token: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        if api_token:
            self.session.headers["Authorization"] = f"Bearer {api_token}"
    
    def check_quota(self) -> dict:
        """Check current quota status."""
        resp = self.session.get(f"{self.base_url}/api/video/quota")
        resp.raise_for_status()
        return resp.json()
    
    def generate_video(
        self,
        script: str,
        character_id: str = "default",
        duration_seconds: int = 30,
        language: str = "en",
    ) -> dict:
        """Generate a video (with quota check)."""
        resp = self.session.post(
            f"{self.base_url}/api/video/generate",
            json={
                "character_id": character_id,
                "script": script,
                "duration_seconds": duration_seconds,
                "language": language,
            },
        )
        
        if resp.status_code == 402:
            data = resp.json()
            raise RuntimeError(f"Quota exceeded: {data.get('message')}")
        
        resp.raise_for_status()
        return resp.json()
    
    def get_history(self, limit: int = 50) -> dict:
        """Get generation history."""
        resp = self.session.get(
            f"{self.base_url}/api/video/history",
            params={"limit": limit},
        )
        resp.raise_for_status()
        return resp.json()
    
    def get_admin_stats(self) -> dict:
        """Get admin statistics (requires admin role)."""
        resp = self.session.get(f"{self.base_url}/api/admin/quota-stats")
        resp.raise_for_status()
        return resp.json()


def main():
    """Demo usage of the API."""
    client = QuotaAPIClient()
    
    # Check quota
    print("📊 Checking quota...")
    quota = client.check_quota()
    print(json.dumps(quota, indent=2))
    
    # Generate a video
    print("\n🎥 Generating video...")
    try:
        result = client.generate_video(
            script="Hello! This is a test video generation.",
            duration_seconds=30,
        )
        print(json.dumps(result, indent=2))
    except RuntimeError as e:
        print(f"❌ Error: {e}")
    
    # Get history
    print("\n📜 Generation history...")
    history = client.get_history(limit=5)
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
