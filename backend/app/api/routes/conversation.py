from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Response,
    status
)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.api.routes.document import (
    verify_knowledge_base
)

from app.services.conversation import (
    ConversationService
)

from app.generation.conversation import (
    ConversationRAGPipeline
)

from app.llm.client import LLMError

from app.schemas.conversation import (
    ConversationCreate,
    ConversationUpdate,
    ConversationResponse,
    ConversationDetailResponse,
    MessageResponse,
    ConversationChatRequest,
    ConversationChatResponse
)


router = APIRouter(
    prefix=(
        "/knowledge-bases/"
        "{knowledge_base_id}/conversations"
    ),

    tags=["Conversations"]
)


def verify_conversation(
    db: Session,
    knowledge_base_id: UUID,
    conversation_id: UUID,
    for_update: bool = False
):

    conversation = ConversationService.get_by_id(
        db=db,

        knowledge_base_id=knowledge_base_id,

        conversation_id=conversation_id,

        for_update=for_update
    )

    if conversation is None:

        raise HTTPException(
            status_code=404,

            detail="Conversation not found"
        )

    return conversation


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED
)
def create_conversation(
    knowledge_base_id: UUID,

    data: ConversationCreate,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    return ConversationService.create(
        db=db,

        knowledge_base_id=knowledge_base_id,

        data=data
    )


@router.get(
    "",
    response_model=list[ConversationResponse]
)
def list_conversations(
    knowledge_base_id: UUID,

    limit: int = Query(
        default=50,
        ge=1,
        le=100
    ),

    offset: int = Query(
        default=0,
        ge=0
    ),

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    return ConversationService.get_all(
        db=db,

        knowledge_base_id=knowledge_base_id,

        limit=limit,

        offset=offset
    )


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse
)
def get_conversation(
    knowledge_base_id: UUID,

    conversation_id: UUID,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    conversation = verify_conversation(
        db,

        knowledge_base_id,

        conversation_id
    )

    messages = ConversationService.get_messages(
        db=db,

        conversation_id=conversation.id,

        limit=100
    )

    return ConversationDetailResponse(
        id=conversation.id,

        knowledge_base_id=(
            conversation.knowledge_base_id
        ),

        title=conversation.title,

        created_at=conversation.created_at,

        messages=[
            MessageResponse.model_validate(message)

            for message in messages
        ]
    )


@router.patch(
    "/{conversation_id}",
    response_model=ConversationResponse
)
def update_conversation(
    knowledge_base_id: UUID,

    conversation_id: UUID,

    data: ConversationUpdate,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    conversation = verify_conversation(
        db,

        knowledge_base_id,

        conversation_id,

        for_update=True
    )

    return ConversationService.update(
        db=db,

        conversation=conversation,

        data=data
    )


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT
)
def delete_conversation(
    knowledge_base_id: UUID,

    conversation_id: UUID,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    conversation = verify_conversation(
        db,

        knowledge_base_id,

        conversation_id,

        for_update=True
    )

    ConversationService.delete(
        db=db,

        conversation=conversation
    )

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )


@router.get(
    "/{conversation_id}/messages",
    response_model=list[MessageResponse]
)
def list_messages(
    knowledge_base_id: UUID,

    conversation_id: UUID,

    limit: int = Query(
        default=50,
        ge=1,
        le=200
    ),

    offset: int = Query(
        default=0,
        ge=0
    ),

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    verify_conversation(
        db,

        knowledge_base_id,

        conversation_id
    )

    return ConversationService.get_messages(
        db=db,

        conversation_id=conversation_id,

        limit=limit,

        offset=offset
    )


@router.post(
    "/{conversation_id}/chat",
    response_model=ConversationChatResponse
)
def conversational_chat(
    knowledge_base_id: UUID,

    conversation_id: UUID,

    data: ConversationChatRequest,

    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    verify_conversation(
        db,

        knowledge_base_id,

        conversation_id
    )

    try:

        return ConversationRAGPipeline.answer(
            db=db,

            knowledge_base_id=knowledge_base_id,

            conversation_id=conversation_id,

            data=data
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,

            detail=str(exc)
        ) from exc

    except LLMError as exc:

        raise HTTPException(
            status_code=502,

            detail=str(exc)
        ) from exc