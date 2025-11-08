"""
Verify JWT token structure and payload.
"""
import requests
import jwt
from datetime import datetime

API_BASE_URL = "http://localhost:8000"

# Login to get a token
response = requests.post(
    f"{API_BASE_URL}/api/auth/login",
    json={
        "email": "test@example.com",
        "password": "testpassword123"
    }
)

if response.status_code == 200:
    data = response.json()
    token = data['access_token']
    
    print("JWT Token Verification")
    print("="*60)
    
    # Decode without verification to inspect payload
    decoded = jwt.decode(token, options={"verify_signature": False})
    
    print(f"\nToken Payload:")
    print(f"  user_id: {decoded.get('user_id')}")
    print(f"  email: {decoded.get('email')}")
    print(f"  iat (issued at): {datetime.fromtimestamp(decoded.get('iat'))}")
    print(f"  exp (expires at): {datetime.fromtimestamp(decoded.get('exp'))}")
    
    # Calculate expiration time
    iat = datetime.fromtimestamp(decoded.get('iat'))
    exp = datetime.fromtimestamp(decoded.get('exp'))
    duration = exp - iat
    hours = duration.total_seconds() / 3600
    
    print(f"\nToken Duration: {hours} hours")
    
    if hours == 24:
        print("✓ Token expiration is correctly set to 24 hours")
    else:
        print(f"✗ Token expiration should be 24 hours, but is {hours} hours")
    
    print("\n" + "="*60)
else:
    print(f"Failed to login: {response.status_code}")
