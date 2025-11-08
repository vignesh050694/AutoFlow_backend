"""
Cache service for storing temporary data with TTL-based expiration.
Used to cache query embeddings and reduce API calls.
"""
import hashlib
from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple
from threading import Lock


class CacheService:
    """
    In-memory cache with TTL-based expiration.
    Thread-safe implementation for concurrent access.
    """
    
    def __init__(self, ttl_seconds: int = 300):
        """
        Initialize cache service.
        
        Args:
            ttl_seconds: Time-to-live for cached items in seconds (default: 300 = 5 minutes)
        """
        self._cache: Dict[str, Tuple[Any, datetime]] = {}
        self.ttl = timedelta(seconds=ttl_seconds)
        self._lock = Lock()
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get cached value if not expired.
        
        Args:
            key: Cache key to retrieve
            
        Returns:
            Cached value if exists and not expired, None otherwise
        """
        with self._lock:
            if key in self._cache:
                value, timestamp = self._cache[key]
                if datetime.now() - timestamp < self.ttl:
                    return value
                else:
                    # Remove expired entry
                    del self._cache[key]
            return None
    
    def set(self, key: str, value: Any) -> None:
        """
        Store value with current timestamp.
        
        Args:
            key: Cache key
            value: Value to cache
        """
        with self._lock:
            self._cache[key] = (value, datetime.now())
    
    def clear(self) -> None:
        """Clear all cached entries."""
        with self._lock:
            self._cache.clear()
    
    def remove(self, key: str) -> bool:
        """
        Remove specific key from cache.
        
        Args:
            key: Cache key to remove
            
        Returns:
            True if key was removed, False if key didn't exist
        """
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def size(self) -> int:
        """
        Get current number of cached items.
        
        Returns:
            Number of items in cache
        """
        with self._lock:
            return len(self._cache)
    
    @staticmethod
    def generate_key(query: str) -> str:
        """
        Generate cache key from query string using MD5 hashing.
        
        Args:
            query: Query string to hash
            
        Returns:
            MD5 hash of the query string
        """
        return hashlib.md5(query.encode()).hexdigest()
