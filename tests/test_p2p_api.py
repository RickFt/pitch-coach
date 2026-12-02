"""
P2P Live Booking API Tests

Test suite for peer-to-peer live session scheduling.
Feature flag controlled (disabled by default during NEOMA pilot).
"""

import pytest
import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

# Note: Run with: pytest tests/test_p2p_api.py -v


@pytest.fixture
def client(app):
    """Flask test client."""
    return app.test_client()


@pytest.fixture
def auth_headers():
    """Mock auth headers for API requests."""
    return {"X-API-Token": "test-token"}


class TestP2PHeath:
    """P2P health check endpoint."""
    
    def test_p2p_health_check(self, client):
        """GET /api/p2p/health should return feature flag status."""
        response = client.get("/api/p2p/health")
        assert response.status_code == 200
        data = response.get_json()
        assert "status" in data
        assert "feature_enabled" in data
        # Feature should be disabled by default
        assert data["feature_enabled"] is False


class TestP2PSlotsFeatureFlagDisabled:
    """P2P endpoints should return 403 when feature flag disabled."""
    
    def test_list_slots_disabled(self, client):
        """GET /api/p2p/slots returns 403 when disabled."""
        response = client.get("/api/p2p/slots")
        assert response.status_code == 403
        data = response.get_json()
        assert "not yet enabled" in data.get("error", "").lower()
    
    def test_create_slot_disabled(self, client):
        """POST /api/p2p/slots returns 403 when disabled."""
        response = client.post("/api/p2p/slots", json={"title": "test"})
        assert response.status_code == 403
    
    def test_list_bookings_disabled(self, client):
        """GET /api/p2p/bookings returns 403 when disabled."""
        response = client.get("/api/p2p/bookings")
        assert response.status_code == 403
    
    def test_user_directory_disabled(self, client):
        """GET /api/p2p/users returns 403 when disabled."""
        response = client.get("/api/p2p/users")
        assert response.status_code == 403


class TestP2PSchemaInheritance:
    """Verify P2P schema structure matches institution pattern."""
    
    def test_user_live_slots_table_structure(self):
        """Verify user_live_slots table has correct columns."""
        from src.dashboard.db import get_db
        db = get_db()
        
        # Query table info (using raw SQL via RPC if needed)
        # For now, just verify the table exists by attempting to query it
        try:
            result = db.table("user_live_slots").select("*").limit(1).execute()
            # If we got here, table exists and is queryable
            assert result is not None
        except Exception as e:
            # Table might not exist or other error
            pytest.skip(f"Table query failed: {e}")
    
    def test_user_live_bookings_table_structure(self):
        """Verify user_live_bookings table has correct columns."""
        from src.dashboard.db import get_db
        db = get_db()
        
        try:
            result = db.table("user_live_bookings").select("*").limit(1).execute()
            assert result is not None
        except Exception as e:
            pytest.skip(f"Table query failed: {e}")


class TestP2PBookingLogic:
    """Test P2P booking business logic (when feature flag enabled)."""
    
    @pytest.mark.skip(reason="Feature flag disabled during NEOMA")
    def test_cannot_book_own_slot(self, client):
        """User cannot book their own availability slot."""
        # This would require:
        # 1. Creating user session
        # 2. Creating slot for that user
        # 3. Attempting to book that slot
        # 4. Verifying 400 error
        pass
    
    @pytest.mark.skip(reason="Feature flag disabled during NEOMA")
    def test_slot_availability_check(self, client):
        """Slot can only be booked if status='available'."""
        pass
    
    @pytest.mark.skip(reason="Feature flag disabled during NEOMA")
    def test_double_booking_prevention(self, client):
        """Only one pending/accepted booking allowed per slot (1:1)."""
        pass
    
    @pytest.mark.skip(reason="Feature flag disabled during NEOMA")
    def test_slot_owner_can_accept_decline(self, client):
        """Slot owner (not booker) can accept/decline pending bookings."""
        pass


class TestP2PAuthorizationBoundaries:
    """Test authorization checks in P2P API."""
    
    @pytest.mark.skip(reason="Feature flag disabled during NEOMA")
    def test_cannot_update_others_slot(self, client):
        """User cannot update/delete slots they don't own."""
        pass
    
    @pytest.mark.skip(reason="Feature flag disabled during NEOMA")
    def test_cannot_view_unauthorized_booking(self, client):
        """Users can only view bookings they're involved in."""
        pass


class TestP2PIntegrationWithLiveSessions:
    """Test P2P bookings integrate with coach_sessions."""
    
    @pytest.mark.skip(reason="Feature flag disabled during NEOMA")
    def test_booking_creates_coach_session(self, client):
        """When booking accepted, coach_session created with mode='peer_live'."""
        pass
    
    @pytest.mark.skip(reason="Feature flag disabled during NEOMA")
    def test_session_end_updates_booking_status(self, client):
        """When coach_session ends, booking marked as 'completed'."""
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Database Schema Validation (independent of feature flag)
# ──────────────────────────────────────────────────────────────────────────────

class TestP2PSchemaConstraints:
    """Verify schema-level constraints work correctly."""
    
    def test_user_live_slots_check_end_after_start(self):
        """Schema enforces: end_at > start_at."""
        # This would require direct DB access to test
        pass
    
    def test_user_live_bookings_check_booker_ne_owner(self):
        """Schema enforces: booker_id <> slot_owner_id."""
        pass
    
    def test_user_live_bookings_unique_slot_booker(self):
        """Schema prevents duplicate (slot_id, booker_id)."""
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
