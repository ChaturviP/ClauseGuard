def validate_output(result: dict) -> dict:
    required = {
        "plain_language_explanation": str,
        "consumer_implications": str,
        "important_watchouts": list,
        "unspecified_information": list
    }

    errors = []

    if not isinstance(result, dict):
        return {
            "valid": False,
            "errors": ["Output must be a JSON object."]
        }

    for field, expected_type in required.items():
        if field not in result:
            errors.append(f"Missing field: {field}")
            continue

        if not isinstance(result[field], expected_type):
            errors.append(f"Invalid type for field: {field}")
            continue

        if expected_type is str and not result[field].strip():
            errors.append(f"Empty field: {field}")

        if expected_type is list:
            if any(
                not isinstance(item, str) or not item.strip()
                for item in result[field]
            ):
                errors.append(
                    f"{field} must contain non-empty strings."
                )

    return {
        "valid": not errors,
        "errors": errors
    }