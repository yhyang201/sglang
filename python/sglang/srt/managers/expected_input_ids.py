from typing import List, Optional, Sequence


def verify_expected_input_ids(
    *, expected_input_ids: Optional[List[int]], input_ids: Optional[Sequence[int]]
) -> None:
    if expected_input_ids is None:
        return
    actual = [] if input_ids is None else list(input_ids)
    if actual == expected_input_ids:
        return
    first_difference = next(
        (
            index
            for index, (got, expected) in enumerate(zip(actual, expected_input_ids))
            if got != expected
        ),
        min(len(actual), len(expected_input_ids)),
    )
    raise ValueError(
        "The prompt ids after media expansion differ from expected_input_ids: "
        f"expected {len(expected_input_ids)} ids, got {len(actual)}, "
        f"first difference at index {first_difference}."
    )
