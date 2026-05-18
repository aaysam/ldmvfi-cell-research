def assert_no_absolute_paths(payload: object, where: str = "config") -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            assert_no_absolute_paths(value, f"{where}.{key}")
    elif isinstance(payload, list | tuple):
        for idx, value in enumerate(payload):
            assert_no_absolute_paths(value, f"{where}[{idx}]")
    elif isinstance(payload, str):
        text = payload.strip()
        if text.startswith("/") or text.startswith("~"):
            raise ValueError(f"Absolute path is not allowed at {where}: {payload}")
