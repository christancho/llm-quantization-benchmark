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
