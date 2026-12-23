from pydantic import BaseModel, Field

from graph_service.dto.common import Message
from graph_service.dto.group_id import GroupId


class AddMessagesRequest(BaseModel):
    group_id: GroupId
    messages: list[Message] = Field(..., description='The messages to add')


class AddEntityNodeRequest(BaseModel):
    uuid: str = Field(..., description='The uuid of the node to add')
    group_id: GroupId
    name: str = Field(..., description='The name of the node to add')
    summary: str = Field(default='', description='The summary of the node to add')
