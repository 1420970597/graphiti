from graph_service.dto import Message


def format_message(message: Message) -> str:
    """Serialize one message as ``role(role_type): content``.

    ``role`` is the optional custom role (user name, bot name, ...). A missing
    role is rendered as an empty string so both ingestion and retrieval produce
    the same text for the same message.
    """
    return f'{message.role or ""}({message.role_type}): {message.content}'
