from layered_representation.semantics import safe_name, semantic_group


def test_semantic_groups() -> None:
    assert semantic_group("person") == "people"
    assert semantic_group("dog") == "animals"
    assert semantic_group("car") == "vehicles"
    assert semantic_group("dining table") == "furniture"
    assert semantic_group("sky-other") == "background"
    assert semantic_group("toaster") == "objects"
    assert safe_name("floor-wood") == "floor_wood"
