def humanize_bytes(bytes_value, decimal_places=2):
    """
    Convert bytes into human-readable format.

    Args:
        bytes_value: Number of bytes to convert
        decimal_places: Number of decimal places to show (default: 2)

    Returns:
        str: Human-readable byte size (e.g., "1.23 MB")

    Examples:
        >>> humanize_bytes(1024)
        '1.00 KB'
        >>> humanize_bytes(1048576)
        '1.00 MB'
        >>> humanize_bytes(1234567890)
        '1.15 GB'
    """
    units = ['B', 'KB', 'MB', 'GB', 'TB', 'PB']

    bytes_value = float(bytes_value)

    for unit in units:
        if abs(bytes_value) < 1024:
            return f"{bytes_value:.{decimal_places}f} {unit}"
        bytes_value /= 1024

    # If we've exhausted all units, return in the largest one
    return f"{bytes_value * 1024:.{decimal_places}f} PB"


def humanize_seconds(seconds):
    """
    Convert seconds into human-readable format.

    Args:
        seconds: Number of seconds to convert

    Returns:
        str: Human-readable duration (e.g., "1h 23m 45s")

    Examples:
        >>> humanize_seconds(45)
        '45s'
        >>> humanize_seconds(125)
        '2m 5s'
        >>> humanize_seconds(3661)
        '1h 1m 1s'
        >>> humanize_seconds(7325)
        '2h 2m 5s'
    """
    seconds = int(seconds)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if secs > 0 or not parts:
        parts.append(f"{secs}s")

    return " ".join(parts)
