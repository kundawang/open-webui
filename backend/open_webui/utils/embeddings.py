import logging
import random
import sys

from fastapi import Request
from open_webui.env import BYPASS_MODEL_ACCESS_CONTROL, GLOBAL_LOG_LEVEL
from open_webui.models.models import Models
from open_webui.models.users import UserModel
from open_webui.routers.ollama import (
    GenerateEmbedForm,
)
from open_webui.routers.ollama import (
    embed as ollama_embed,
)
from open_webui.routers.openai import embeddings as openai_embeddings
from open_webui.utils.embedding_filters import (
    bypass_embedding_filters,
    run_embedding_filter_cycle,
)
from open_webui.utils.models import check_model_access, add_tether_model
from open_webui.utils.payload import convert_embed_payload_openai_to_ollama
from open_webui.utils.response import convert_embedding_response_ollama_to_openai

logging.basicConfig(stream=sys.stdout, level=GLOBAL_LOG_LEVEL)
log = logging.getLogger(__name__)


async def generate_embeddings(
    request: Request,
    form_data: dict,
    user: UserModel,
    bypass_filter: bool = False,
):
    """
    Dispatch and handle embeddings generation based on the model type (OpenAI, Ollama).

    Args:
        request (Request): The FastAPI request context.
        form_data (dict): The input data sent to the endpoint.
        user (UserModel): The authenticated user.
        bypass_filter (bool): If True, disables access filtering (default False).

    Returns:
        dict: The embeddings response, following OpenAI API compatibility.
    """
    if BYPASS_MODEL_ACCESS_CONTROL:
        bypass_filter = True

    # Attach extra metadata from request.state if present
    if hasattr(request.state, 'metadata'):
        if 'metadata' not in form_data:
            form_data['metadata'] = request.state.metadata
        else:
            form_data['metadata'] = {
                **form_data['metadata'],
                **request.state.metadata,
            }

    models = await add_tether_model(request, user, form_data.get('model'))

    model_id = form_data.get('model')
    if model_id not in models:
        raise Exception('Model not found')
    model = models[model_id]

    # Access filtering
    if not bypass_filter and user.role == 'user':
        await check_model_access(user, model)

    # Ollama backend — use /api/embed which supports batch input natively
    if model.get('owned_by') == 'ollama':
        ollama_payload = convert_embed_payload_openai_to_ollama(form_data)
        response = await ollama_embed(
            request=request,
            form_data=GenerateEmbedForm(**ollama_payload),
            user=user,
        )
        return convert_embedding_response_ollama_to_openai(response)

    # Default: OpenAI or compatible backend
    # The function-level bypass flag (e.g. BYPASS_MODEL_ACCESS_CONTROL) and the
    # request.state one both honor the explicit "skip filters" contract.
    state_bypass = getattr(request.state, 'bypass_filter', False)
    if bypass_filter or bypass_embedding_filters(request, user) or state_bypass:
        # Internal/system calls and explicit bypass paths keep their original
        # contract: no filters in the loop, no extra usage record.
        return await openai_embeddings(
            request=request,
            form_data=form_data,
            user=user,
        )

    # User-initiated embedding: run the same authorized inlet/outlet filter
    # lifecycle chat requests use. The inlet sees the OpenAI-style payload
    # (and may reject it or adjust allow-listed metadata) before the provider
    # exchange; the outlet reconciles the provider's usage exactly once.
    return await run_embedding_filter_cycle(
        request=request,
        model_info=model,
        body=form_data,
        user=user,
        provider_call=lambda body: openai_embeddings(request=request, form_data=body, user=user),
    )
