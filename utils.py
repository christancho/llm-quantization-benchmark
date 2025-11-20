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


def calculate_throughput(num_tokens, time_seconds):
    """
    Calculate tokens per second throughput.

    Args:
        num_tokens: Number of tokens generated
        time_seconds: Time taken in seconds

    Returns:
        float: Tokens per second

    Examples:
        >>> calculate_throughput(100, 10)
        10.0
        >>> calculate_throughput(50, 2.5)
        20.0
    """
    if time_seconds <= 0:
        return 0.0
    return num_tokens / time_seconds


def calculate_semantic_similarity(text1, text2):
    """
    Calculate semantic similarity between two texts using embeddings.

    Args:
        text1: First text
        text2: Second text

    Returns:
        float: Cosine similarity score (0-1, where 1 is identical)

    Note:
        Requires sentence-transformers to be installed.
    """
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode([text1, text2])

    # Calculate cosine similarity
    similarity = np.dot(embeddings[0], embeddings[1]) / (
        np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
    )

    return float(similarity)
