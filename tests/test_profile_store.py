"""Tests for the user profile model and JSON store."""

import pytest
from pydantic import ValidationError

from profile_store import ProfileStore, UserProfile


def test_profile_model_validation_and_prompt_dict():
    profile = UserProfile(
        interests=["tag_eco_1", "tag_soc_1", "tag_eco_1"],
        about="  Люблю природу  ",
    )

    assert profile.interests == ["tag_eco_1", "tag_soc_1"]
    assert profile.about == "Люблю природу"
    assert profile.to_prompt_dict() == {
        "interests": ["Экологическое", "Социальное"],
        "about": "Люблю природу",
    }

    with pytest.raises(ValidationError):
        UserProfile(interests=["bad_tag"])


def test_profile_store_persistence(tmp_path):
    path = tmp_path / "profile.json"
    store = ProfileStore(str(path))
    assert store.get().interests == []

    store.update(UserProfile(interests=["tag_eco_1"], about="Эко-волонтёр"))

    reloaded = ProfileStore(str(path))
    assert reloaded.get().about == "Эко-волонтёр"
    assert reloaded.prompt_profile() == {
        "interests": ["Экологическое"],
        "about": "Эко-волонтёр",
    }
