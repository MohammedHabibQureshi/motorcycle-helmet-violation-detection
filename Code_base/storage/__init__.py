"""
Storage module for Helmet Violation Detection System.
"""

from .database import ViolationDatabase, create_database

__all__ = [
    "ViolationDatabase",
    "create_database",
]