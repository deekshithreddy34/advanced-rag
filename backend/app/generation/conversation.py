from uuid import UUID

from sqlalchemy.orm import Session

from app.models.message import MessageRole

from app.services.conversation import (
    ConversationService
)

from app.retrieval.conversational import (
    ConversationalQueryRewriter,
    ConversationalQuery
)

from app.generation.pipeline import RAGPipeline

from app.schemas.chat import ChatRequest

from app.schemas.conversation import (
    ConversationChatRequest,
    ConversationChatResponse
)


class ConversationRAGPipeline:

    @staticmethod
    def answer(
        db: Session,
        knowledge_base_id: UUID,
        conversation_id: UUID,
        data: ConversationChatRequest
    ) -> ConversationChatResponse:

        try:

            # Step 1: Fetch and lock conversation
            conversation = (
                ConversationService.get_by_id(
                    db=db,

                    knowledge_base_id=knowledge_base_id,

                    conversation_id=conversation_id,

                    for_update=True
                )
            )

            if conversation is None:

                raise ValueError(
                    "Conversation not found"
                )

            # Step 2: Initialize original query
            rewritten_query = ConversationalQuery(
                original_query=data.query,

                standalone_query=data.query,

                rewritten=False,

                history_messages_used=0
            )

            # Step 3: Load recent conversation history
            if data.use_conversation_history:

                history = (
                    ConversationService.get_recent_messages(
                        db=db,

                        conversation_id=conversation.id,

                        limit=data.history_limit
                    )
                )

                # Step 4: Resolve conversation references
                rewritten_query = (
                    ConversationalQueryRewriter.rewrite(
                        query=data.query,

                        messages=history
                    )
                )

            # Step 5: Prepare standalone RAG request
            rag_payload = data.model_dump(
                exclude={
                    "use_conversation_history",
                    "history_limit"
                }
            )

            rag_payload["query"] = (
                rewritten_query.standalone_query
            )

            rag_request = ChatRequest.model_validate(
                rag_payload
            )

            # Step 6: Execute existing RAG pipeline
            rag_response = RAGPipeline.answer(
                db=db,

                knowledge_base_id=knowledge_base_id,

                data=rag_request
            )

            # Preserve original question in response
            rag_response.question = data.query

            # Step 7: Save original user message
            user_message = (
                ConversationService.add_message(
                    db=db,

                    conversation_id=conversation.id,

                    role=MessageRole.USER,

                    content=data.query
                )
            )

            # Step 8: Create citation snapshots
            source_snapshots = [
                source.model_dump(mode="json")

                for source in rag_response.sources
            ]

            # Step 9: Prepare retrieval metadata
            retrieval_metadata = {
                "original_question": data.query,

                "standalone_query": (
                    rewritten_query.standalone_query
                ),

                "query_rewritten": (
                    rewritten_query.rewritten
                ),

                "history_messages_used": (
                    rewritten_query.history_messages_used
                ),

                "strategy": rag_response.strategy,

                "model": rag_response.model,

                "insufficient_evidence": (
                    rag_response.insufficient_evidence
                ),

                "citation_ids_valid": (
                    rag_response.citation_ids_valid
                ),

                "usage": (
                    rag_response.usage.model_dump(
                        mode="json"
                    )
                ),

                "metrics": (
                    rag_response.metrics.model_dump(
                        mode="json"
                    )
                ),

                "request_config": (
                    data.model_dump(
                        mode="json",
                        exclude={"query"}
                    )
                )
            }

            # Step 10: Save assistant message
            assistant_message = (
                ConversationService.add_message(
                    db=db,

                    conversation_id=conversation.id,

                    role=MessageRole.ASSISTANT,

                    content=rag_response.answer,

                    sources=source_snapshots,

                    retrieval_metadata=retrieval_metadata
                )
            )

            # Step 11: Generate initial conversation title
            if conversation.title == "New Conversation":

                conversation.title = data.query[:80]

            # Step 12: Persist the complete turn
            db.commit()

            return ConversationChatResponse(
                conversation_id=conversation.id,

                user_message_id=user_message.id,

                assistant_message_id=assistant_message.id,

                original_question=data.query,

                standalone_query=(
                    rewritten_query.standalone_query
                ),

                history_messages_used=(
                    rewritten_query.history_messages_used
                ),

                response=rag_response
            )

        except Exception:

            db.rollback()

            raise