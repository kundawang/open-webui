from __future__ import annotations

import asyncio
import base64
import io
import logging
import posixpath
from copy import deepcopy
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
    status,
)
from fastapi.responses import FileResponse, RedirectResponse
from open_webui.config import BYPASS_ADMIN_ACCESS_CONTROL
from open_webui.constants import ERROR_MESSAGES
from open_webui.env import (
    BYPASS_MODEL_ACCESS_CONTROL,
    ENABLE_PROFILE_IMAGE_URL_FORWARDING,
    PROFILE_IMAGE_ALLOWED_MIME_TYPES,
)
from open_webui.events import EVENTS, publish_event
from open_webui.internal.db import get_async_session
from open_webui.models.access_grants import AccessGrants
from open_webui.models.config import Config
from open_webui.models.files import Files
from open_webui.models.groups import Groups
from open_webui.models.model_history import ModelHistories, ModelHistoryModel, ModelHistoryResponse
from open_webui.models.models import (
    ModelAccessListResponse,
    ModelAccessResponse,
    ModelForm,
    ModelListResponse,
    ModelMeta,
    ModelModel,
    ModelParams,
    ModelResponse,
    Models,
)
from open_webui.storage.provider import Storage
from open_webui.utils.access_control import (
    filter_allowed_access_grants,
    has_permission,
    validate_access_grants,
)
from open_webui.utils.access_control.files import has_access_to_file
from open_webui.utils.access_control.notes import has_note_access
from open_webui.utils.auth import get_admin_user, get_verified_user
from open_webui.utils.chat_variables import get_chat_variables_schema
from open_webui.utils.models import add_tether_model, get_all_models
from open_webui.utils.prompt_suggestions import (
    MAX_SUGGESTIONS,
    SuggestionPreviewError,
    generate_opening_suggestions,
    instruction_hash,
    issue_preview_token,
    merge_suggestions,
    read_preview_token,
    sanitize_selected,
)
from open_webui.utils.validate import BACKGROUND_IMAGE_MAX_BYTES, validate_background_image
from open_webui.utils.voice_avatar import (
    ANIMATION_MAX_BYTES,
    AVATAR_MAX_BYTES,
    validate_voice_animation,
    validate_voice_avatar,
)
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

log = logging.getLogger(__name__)

router = APIRouter()


def model_response(model):
    return model.model_dump() if model is not None else None


async def _check_model_controls(form, previous, user, request):
    old = previous.params.model_dump().get('model_controls', {}) if previous else {}
    if 'model_controls' not in form.params.model_fields_set:
        if old:
            form.params.model_controls = previous.params.model_controls
        return
    controls = form.params.model_dump().get('model_controls', {})
    if controls:
        if not request.app.state.MODELS:
            await get_all_models(request, user=user)
        base = request.app.state.MODELS.get(form.base_model_id or form.id, {})
        if 'pipe' in base or base.get('owned_by') == 'router':
            raise HTTPException(400, 'Model controls require a server-managed provider model.')


def add_chat_variables_schema(model_dict: dict) -> dict:
    system = (model_dict.get('params') or {}).get('system') if isinstance(model_dict.get('params'), dict) else None
    schema = get_chat_variables_schema(system)
    if schema:
        model_dict.setdefault('meta', {})['chat_variables_schema'] = schema
    elif isinstance(model_dict.get('meta'), dict):
        model_dict['meta'].pop('chat_variables_schema', None)
    return model_dict


def _safe_static_redirect_path(url: str) -> str | None:
    """
    If url is a same-origin static asset path, return a normalized path safe for
    RedirectResponse Location. Otherwise None (caller should fall back to default).
    Rejects traversal (..), encoded dots, query/fragment, and non-/static targets.
    """
    if not url or not isinstance(url, str):
        return None
    path = url.split('?', 1)[0].split('#', 1)[0].strip()
    for _ in range(2):
        decoded = unquote(path)
        if decoded == path:
            break
        path = decoded
    # Fail closed: a value still encoded after the cap would be decoded further downstream.
    if unquote(path) != path:
        return None
    if '\x00' in path or '\\' in path:
        return None
    if not path.startswith('/'):
        return None
    normalized = posixpath.normpath(path)
    if normalized in ('.', '/'):
        return None
    if not (normalized == '/static' or normalized.startswith('/static/')):
        return None
    if normalized == '/static':
        return '/static/'
    return normalized


def is_valid_model_id(model_id: str) -> bool:
    return model_id and len(model_id) <= 256 and not any(char.isspace() for char in model_id)


async def require_model_write_access(model: ModelModel, user, db: AsyncSession) -> None:
    """Authorize the caller to edit a workspace model.

    Owners, admins (when admin access control bypass is enabled) and holders
    of a ``write`` access grant pass. Revoked grants therefore fail here on
    every subsequent preview/confirm call.
    """
    if user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL:
        return
    if model.user_id == user.id:
        return
    if await AccessGrants.has_access(
        user_id=user.id,
        resource_type='model',
        resource_id=model.id,
        permission='write',
        db=db,
    ):
        return
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail=ERROR_MESSAGES.ACCESS_PROHIBITED,
    )


def _model_system_prompt(model: ModelModel) -> str:
    params = model.params.model_dump() if hasattr(model.params, 'model_dump') else (model.params or {})
    system = params.get('system')
    return system if isinstance(system, str) else ''


async def _verify_image_access(url: str, user, db):
    file_id = url.split('/')[-2]
    file = await Files.get_file_by_id(file_id, db=db)
    if not file or not (
        user.role == 'admin' or file.user_id == user.id or await has_access_to_file(file_id, 'read', user, db=db)
    ):
        raise HTTPException(status_code=403, detail='Image is not accessible.')
    return file


async def _verify_images(meta: ModelMeta, user, db, previous: ModelMeta | None = None) -> None:
    url = meta.profile_image_url
    if url and url.startswith('/api/v1/files/') and not (previous and url == previous.profile_image_url):
        await _verify_image_access(url, user, db)

    url = meta.background_image_url
    if not url or (previous and url == previous.background_image_url):
        return
    file = await _verify_image_access(url, user, db)
    try:
        path = await asyncio.to_thread(Storage.get_file, file.path)
        with open(path, 'rb') as image:
            data = await asyncio.to_thread(image.read, BACKGROUND_IMAGE_MAX_BYTES + 1)
        content_type = await asyncio.to_thread(validate_background_image, data)
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if (file.meta or {}).get('content_type') != content_type:
        if not await Files.update_file_metadata_by_id(file.id, {'content_type': content_type}, db=db):
            raise HTTPException(status_code=500, detail='Could not validate background image.')


async def _verify_voice_avatar(avatar, user, db, previous=None) -> None:
    if not avatar:
        return
    assets = {avatar.file_id: (AVATAR_MAX_BYTES, validate_voice_avatar)}
    for asset in [*avatar.states.values(), *avatar.gestures]:
        if asset.file_id == avatar.file_id:
            raise HTTPException(status_code=400, detail='An animation must be a VRMA file, not the avatar.')
        assets[asset.file_id] = (ANIMATION_MAX_BYTES, validate_voice_animation)
    previous_assets = (
        (
            {previous.file_id: validate_voice_avatar}
            | {asset.file_id: validate_voice_animation for asset in [*previous.states.values(), *previous.gestures]}
        )
        if previous
        else {}
    )
    for file_id, (limit, validate) in assets.items():
        if previous_assets.get(file_id) is validate:
            continue
        file = await Files.get_file_by_id(file_id, db=db)
        if not file or not (
            user.role == 'admin' or file.user_id == user.id or await has_access_to_file(file_id, 'read', user, db=db)
        ):
            raise HTTPException(status_code=403, detail='Avatar or animation file is not accessible. Upload it again.')
        try:
            path = await asyncio.to_thread(Storage.get_file, file.path)
            with open(path, 'rb') as source:
                data = await asyncio.to_thread(source.read, limit + 1)
            await asyncio.to_thread(validate, data)
        except (ValueError, OSError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error


async def _verify_knowledge_file_access(
    knowledge_items: list | None,
    user,
    db: AsyncSession,
) -> None:
    """Raise 403 if any knowledge item references a file the caller cannot read."""
    if not knowledge_items or user.role == 'admin':
        return
    for item in knowledge_items:
        if not isinstance(item, dict) or item.get('type') != 'file':
            continue
        file_id = item.get('id')
        if not file_id:
            continue
        if not await has_access_to_file(file_id, 'read', user, db=db):
            log.warning(
                'knowledge file access denied: user %s cannot read file %s',
                user.id,
                file_id,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ERROR_MESSAGES.ACCESS_PROHIBITED,
            )


# Get Models


PAGE_ITEM_COUNT = 30


@router.get(
    '/list',
    response_model=ModelAccessListResponse,
    response_model_exclude={'items': {'__all__': {'meta': {'profile_image_url'}}}},
)  # do NOT use "/" as path, conflicts with main.py
async def get_models(
    query: str | None = None,
    view_option: str | None = None,
    tag: str | None = None,
    order_by: str | None = None,
    direction: str | None = None,
    page: int | None = 1,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    limit = PAGE_ITEM_COUNT

    page = max(1, page)
    skip = (page - 1) * limit

    filter = {}
    if query:
        filter['query'] = query
    if view_option:
        filter['view_option'] = view_option
    if tag:
        filter['tag'] = tag
    if order_by:
        filter['order_by'] = order_by
    if direction:
        filter['direction'] = direction

    # Pre-fetch user group IDs once - used for both filter and write_access check
    groups = await Groups.get_groups_by_member_id(user.id, db=db, include_inherited=True)
    user_group_ids = {group.id for group in groups}

    if not user.role == 'admin' or not BYPASS_ADMIN_ACCESS_CONTROL:
        if groups:
            filter['group_ids'] = [group.id for group in groups]

        filter['user_id'] = user.id

    result = await Models.search_models(user.id, filter=filter, skip=skip, limit=limit, db=db)

    # Batch-fetch writable model IDs in a single query instead of N has_access calls
    model_ids = [model.id for model in result.items]
    writable_model_ids = await AccessGrants.get_accessible_resource_ids(
        user_id=user.id,
        resource_type='model',
        resource_ids=model_ids,
        permission='write',
        user_group_ids=user_group_ids,
        db=db,
    )

    # Strip profile_image_url from meta — images are served via /model/profile/image.
    items = []
    for model in result.items:
        data = add_chat_variables_schema(model_response(model))
        if data.get('meta'):
            data['meta'].pop('profile_image_url', None)
        write_access = (
            (user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL)
            or user.id == model.user_id
            or model.id in writable_model_ids
        )
        # Strip params (system prompt and other curated config) for read-only
        # callers, mirroring the per-id endpoint.
        if not write_access:
            data['params'] = {}
        items.append(ModelAccessResponse(**data, write_access=write_access))

    return ModelAccessListResponse(
        items=items,
        total=result.total,
    )


# Get Base Models


@router.get('/all', response_model=list[ModelResponse])
async def get_all_model_records(user=Depends(get_admin_user), db: AsyncSession = Depends(get_async_session)):
    return await Models.get_all_models(db=db)


@router.get('/base/tags', response_model=list[str])
async def get_base_model_tags(user=Depends(get_admin_user), db: AsyncSession = Depends(get_async_session)):
    tags = await Models.get_all_tags(user_id=user.id, is_admin=True, is_base_model=True, db=db)
    return sorted(tags)


@router.get('/base', response_model=list[ModelResponse])
async def get_base_models(
    tag: str | None = None,
    user=Depends(get_admin_user),
    db: AsyncSession = Depends(get_async_session),
):
    return await Models.get_base_models(tag=tag, db=db)


# Get Model Tags


@router.get('/tags', response_model=list[str])
async def get_model_tags(user=Depends(get_verified_user), db: AsyncSession = Depends(get_async_session)):
    tags = await Models.get_all_tags(
        user_id=user.id,
        is_admin=(user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL),
        db=db,
    )
    return sorted(tags)


# Create New Model


@router.post('/create', response_model=ModelModel | None)
async def create_new_model(
    request: Request,
    form_data: ModelForm,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    """Create a new workspace model entry."""
    if user.role != 'admin' and not await has_permission(
        user.id, 'workspace.models', await Config.get('user.permissions'), db=db
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.UNAUTHORIZED,
        )

    if not is_valid_model_id(form_data.id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ERROR_MESSAGES.MODEL_ID_TOO_LONG,
        )
    if form_data.base_model_id == form_data.id:
        # Should never be stored: a model cannot be based on itself.
        form_data.base_model_id = None

    model = await Models.get_model_by_id(form_data.id, db=db)
    if model:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.MODEL_ID_TAKEN,
        )

    if user.role != 'admin':
        if not form_data.base_model_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=ERROR_MESSAGES.UNAUTHORIZED,
            )

        if not request.app.state.MODELS:
            await get_all_models(request, user=user)
        for base_model in request.app.state.MODELS.values():
            base_model_id = base_model.get('id')
            if base_model.get('preset') or not base_model_id:
                continue

            if form_data.id == base_model_id or (
                base_model.get('owned_by') == 'ollama' and form_data.id == base_model_id.split(':', 1)[0]
            ):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail=ERROR_MESSAGES.MODEL_ID_TAKEN,
                )

    await _verify_knowledge_file_access(
        getattr(form_data.meta, 'knowledge', None) if form_data.meta else None,
        user,
        db,
    )

    await _verify_images(form_data.meta, user, db)
    await _verify_voice_avatar(form_data.meta.voice_avatar, user, db)

    form_data.access_grants = await filter_allowed_access_grants(
        await Config.get('user.permissions'),
        user.id,
        user.role,
        form_data.access_grants,
        resource_type='model',
    )

    await _check_model_controls(form_data, None, user, request)
    model = await Models.insert_new_model(form_data, user.id, db=db)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.DEFAULT(),
        )

    await publish_event(
        request,
        EVENTS.MODEL_CREATED,
        actor=user,
        subject_id=model.id,
        data={'name': model.name},
    )
    return model_response(model)


# Export Models


class ModelExportResponse(ModelModel):
    background_image_data: str | None = None


@router.get('/export', response_model=list[ModelExportResponse])
async def export_models(
    request: Request,
    ids: list[str] | None = Query(None),
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    if user.role != 'admin' and not await has_permission(
        user.id,
        'workspace.models_export',
        await Config.get('user.permissions'),
        db=db,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.UNAUTHORIZED,
        )

    if user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL:
        models = await Models.get_models(db=db, ids=ids)
    else:
        models = await Models.get_models(writable_by_user_id=user.id, db=db, ids=ids)
    if ids is not None:
        requested = set(ids)
        if requested != {model.id for model in models}:
            raise HTTPException(status_code=403, detail=ERROR_MESSAGES.ACCESS_PROHIBITED)
    exported = []
    for model in models:
        data = model_response(model)
        url = model.meta.background_image_url
        if url:
            try:
                file = await Files.get_file_by_id(url.split('/')[-2], db=db)
                if not file:
                    raise ValueError('Image file is missing')
                path = await asyncio.to_thread(Storage.get_file, file.path)
                with open(path, 'rb') as image:
                    image_data = await asyncio.to_thread(image.read, BACKGROUND_IMAGE_MAX_BYTES + 1)
                content_type = await asyncio.to_thread(validate_background_image, image_data)
                data['background_image_data'] = f'data:{content_type};base64,' + base64.b64encode(image_data).decode(
                    'ascii'
                )
                data['meta']['background_image_url'] = None
            except Exception as error:
                raise HTTPException(
                    status_code=400, detail=f'Could not export background for model {model.id}.'
                ) from error
        url = model.meta.profile_image_url
        if url and url.startswith('/api/v1/files/'):
            try:
                file = await Files.get_file_by_id(url.split('/')[-2], db=db)
                path = await asyncio.to_thread(Storage.get_file, file.path)
                image_data = base64.b64encode(await asyncio.to_thread(Path(path).read_bytes)).decode('ascii')
                data['meta']['profile_image_url'] = f'data:{file.meta["content_type"]};base64,{image_data}'
            except Exception:
                log.warning('Could not export profile image for model %s', model.id)
                data['meta']['profile_image_url'] = None
        exported.append(data)
    return exported


# Import Models


class ModelsImportForm(BaseModel):
    models: list[dict]


@router.post('/import', response_model=bool)
async def import_models(
    request: Request,
    user=Depends(get_verified_user),
    form_data: ModelsImportForm = (...),
    db: AsyncSession = Depends(get_async_session),
):
    if user.role != 'admin' and not await has_permission(
        user.id,
        'workspace.models_import',
        await Config.get('user.permissions'),
        db=db,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.UNAUTHORIZED,
        )
    try:
        data = form_data.models
        if isinstance(data, list):
            # Batch-fetch all existing models in one query to avoid N+1
            model_ids = [
                model_data.get('id')
                for model_data in data
                if model_data.get('id') and is_valid_model_id(model_data.get('id'))
            ]
            existing_models = {
                model.id: model for model in (await Models.get_models_by_ids(model_ids, db=db) if model_ids else [])
            }

            # Batch-resolve write permissions in one query instead of
            # per-model has_access calls (N+1 avoidance).
            existing_model_ids = list(existing_models.keys())
            if user.role != 'admin' and existing_model_ids:
                groups = await Groups.get_groups_by_member_id(user.id, db=db, include_inherited=True)
                user_group_ids = {group.id for group in groups}
                writable_model_ids = await AccessGrants.get_accessible_resource_ids(
                    user_id=user.id,
                    resource_type='model',
                    resource_ids=existing_model_ids,
                    permission='write',
                    user_group_ids=user_group_ids,
                    db=db,
                )
            else:
                writable_model_ids = set(existing_model_ids)

            base_model_ids = None
            imported_ids = []
            for model_data in data:
                model_id = model_data.get('id')

                if model_id and is_valid_model_id(model_id):
                    if model_data.get('base_model_id') == model_id:
                        # Should never be stored: heal bad exports/API payloads.
                        model_data['base_model_id'] = None

                    # Defense-in-depth: skip models referencing inaccessible files
                    try:
                        await _verify_knowledge_file_access(
                            (model_data.get('meta') or {}).get('knowledge'),
                            user,
                            db,
                        )
                    except HTTPException:
                        log.warning(
                            'import_models: user %s skipped model %s (knowledge file access denied)',
                            user.id,
                            model_id,
                        )
                        continue

                    existing_model = existing_models.get(model_id)
                    if existing_model:
                        # Enforce ownership/write-access before allowing overwrite
                        if (
                            user.role != 'admin'
                            and existing_model.user_id != user.id
                            and model_id not in writable_model_ids
                        ):
                            raise HTTPException(
                                status_code=status.HTTP_401_UNAUTHORIZED,
                                detail=ERROR_MESSAGES.MODEL_ID_TAKEN,
                            )

                        if (
                            user.role != 'admin'
                            and existing_model.base_model_id
                            and not model_data.get('base_model_id', existing_model.base_model_id)
                        ):
                            log.warning(
                                'import_models: user %s skipped model %s (cannot clear base model)',
                                user.id,
                                model_id,
                            )
                            continue

                        # Update existing model
                        model_data['meta'] = {
                            **existing_model.meta.model_dump(),
                            **(model_data.get('meta') or {}),
                        }
                        model_data['params'] = model_data.get('params', {})

                        updated_model = ModelForm(**{**existing_model.model_dump(), **model_data})
                        imported_model = updated_model
                    else:
                        # Insert new model
                        model_data['meta'] = model_data.get('meta', {})
                        model_data['params'] = model_data.get('params', {})
                        new_model = ModelForm(**model_data)

                        if user.role != 'admin':
                            if not new_model.base_model_id:
                                log.warning(
                                    'import_models: user %s skipped model %s (no base model set)',
                                    user.id,
                                    model_id,
                                )
                                continue

                            if base_model_ids is None:
                                base_model_ids = set()
                                if not request.app.state.MODELS:
                                    await get_all_models(request, user=user)
                                for base_model in request.app.state.MODELS.values():
                                    base_model_id = base_model.get('id')
                                    if base_model.get('preset') or not base_model_id:
                                        continue

                                    base_model_ids.add(base_model_id)
                                    if base_model.get('owned_by') == 'ollama':
                                        base_model_ids.add(base_model_id.split(':', 1)[0])

                            if model_id in base_model_ids:
                                raise HTTPException(
                                    status_code=status.HTTP_401_UNAUTHORIZED,
                                    detail=ERROR_MESSAGES.MODEL_ID_TAKEN,
                                )

                        new_model.access_grants = await filter_allowed_access_grants(
                            await Config.get('user.permissions'),
                            user.id,
                            user.role,
                            new_model.access_grants,
                            resource_type='model',
                        )
                        imported_model = new_model

                    await _check_model_controls(imported_model, existing_model, user, request)
                    uploaded = None
                    save_attempted = False
                    try:
                        encoded = model_data.pop('background_image_data', None)
                        if encoded is not None:
                            if (
                                not isinstance(encoded, str)
                                or len(encoded) > 4 * ((BACKGROUND_IMAGE_MAX_BYTES + 2) // 3) + 64
                            ):
                                raise ValueError('Background image must be at most 5 MiB.')
                            header, payload = encoded.split(',', 1)
                            image_data = base64.b64decode(payload, validate=True)
                            content_type = await asyncio.to_thread(validate_background_image, image_data)
                            if header != f'data:{content_type};base64':
                                raise ValueError('Invalid background image data URI.')
                            from fastapi import UploadFile
                            from open_webui.routers.files import upload_file_handler

                            uploaded = await upload_file_handler(
                                request,
                                file=UploadFile(
                                    file=io.BytesIO(image_data),
                                    filename='background.' + content_type.split('/')[1],
                                ),
                                metadata=None,
                                process=False,
                                user=user,
                                db=db,
                            )
                            imported_model.meta.background_image_url = f'/api/v1/files/{uploaded.id}/content'
                        await _verify_images(
                            imported_model.meta, user, db, existing_model.meta if existing_model else None
                        )
                        if existing_model and 'voice_avatar' not in imported_model.meta.model_fields_set:
                            imported_model.meta.voice_avatar = existing_model.meta.voice_avatar
                        await _verify_voice_avatar(
                            imported_model.meta.voice_avatar,
                            user,
                            db,
                            existing_model.meta.voice_avatar if existing_model else None,
                        )
                        save_attempted = True
                        saved = (
                            await Models.update_model_by_id(model_id, imported_model, db=db, user_id=user.id)
                            if existing_model
                            else await Models.insert_new_model(user_id=user.id, form_data=imported_model, db=db)
                        )
                        if not saved:
                            raise HTTPException(status_code=500, detail=f'Could not import model {model_id}.')
                    except Exception:
                        # A failed response can follow a commit; history may retain this upload.
                        if uploaded and not save_attempted:
                            try:
                                await Files.delete_file_by_id(uploaded.id, db=db)
                                await asyncio.to_thread(Storage.delete_file, uploaded.path)
                            except Exception:
                                log.exception('Could not clean up failed model background upload')
                        raise

                    imported_ids.append(model_id)
            await publish_event(
                request,
                EVENTS.MODEL_IMPORTED,
                actor=user,
                subject_type='model',
                data={'count': len(imported_ids), 'model_ids': imported_ids},
            )
            return True
        else:
            raise HTTPException(status_code=400, detail='Invalid JSON format')
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as e:
        log.exception(e)
        raise HTTPException(status_code=500, detail=str(e))


# Sync Models


class SyncModelsForm(BaseModel):
    models: list[ModelModel] = []


@router.post('/sync', response_model=list[ModelModel])
async def sync_models(
    request: Request,
    form_data: SyncModelsForm,
    user=Depends(get_admin_user),
    db: AsyncSession = Depends(get_async_session),
):
    existing = {model.id: model for model in await Models.get_models_by_ids([m.id for m in form_data.models], db=db)}
    for model in form_data.models:
        previous = existing.get(model.id)
        await _check_model_controls(model, previous, user, request)
        if previous and 'voice_avatar' not in model.meta.model_fields_set:
            model.meta.voice_avatar = previous.meta.voice_avatar
        await _verify_voice_avatar(model.meta.voice_avatar, user, db, previous.meta.voice_avatar if previous else None)
        if previous and 'background_image_url' not in model.meta.model_fields_set:
            model.meta.background_image_url = previous.meta.background_image_url
        await _verify_images(model.meta, user, db, previous.meta if previous else None)
    models = await Models.sync_models(user.id, form_data.models, db=db)
    await publish_event(
        request,
        EVENTS.MODEL_SYNCED,
        actor=user,
        subject_type='model',
        data={'count': len(models), 'model_ids': [model.id for model in models]},
    )
    return models


# Get Model By Id


class ModelIdForm(BaseModel):
    id: str


# Note: We're not using the typical url path param here, but instead using a query parameter to allow '/' in the id
@router.get('/model', response_model=ModelAccessResponse | None)
async def get_model_by_id(id: str, user=Depends(get_verified_user), db: AsyncSession = Depends(get_async_session)):
    model = await Models.get_model_by_id(id, db=db)
    if model:
        write_access = (
            (user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL)
            or user.id == model.user_id
            or await AccessGrants.has_access(
                user_id=user.id,
                resource_type='model',
                resource_id=model.id,
                permission='write',
                db=db,
            )
        )

        if write_access or await AccessGrants.has_access(
            user_id=user.id,
            resource_type='model',
            resource_id=model.id,
            permission='read',
            db=db,
        ):
            model_dict = model_response(model)
            model_dict = add_chat_variables_schema(model_dict)
            # Strip params (system prompt and other admin-curated config)
            # for read-only callers — matches the params strip already
            # enforced on /api/models in utils/models.py.  Owners, admins
            # under BYPASS_ADMIN_ACCESS_CONTROL, and write-grant holders
            # still receive the full object so the workspace edit UI keeps
            # working for users who legitimately curate the model.
            if not write_access:
                model_dict['params'] = {}
            return ModelAccessResponse(
                **model_dict,
                write_access=write_access,
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=ERROR_MESSAGES.ACCESS_PROHIBITED,
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ERROR_MESSAGES.NOT_FOUND,
        )


# Opening-question (starter prompt) suggestions
#
# The preview endpoint only sends the current system instructions the caller
# is allowed to edit plus a capped metadata context to the configured task
# model. It is read-only: suggestions are returned for review and are only
# persisted by /suggestions/confirm after the author explicitly selects
# them. Preview tokens bind the response to the model revision/instruction
# hash at generation time, so a stale preview cannot be applied after another
# author edits the instructions or the caller's write grant is revoked.


class ModelSuggestionContextForm(BaseModel):
    name: str | None = Field(default=None, max_length=500)
    description: str | None = Field(default=None, max_length=2000)
    locale: str | None = Field(default=None, max_length=20)


class ModelSuggestionPreviewForm(BaseModel):
    # Existing assistant being edited. When omitted the request is a
    # create-draft preview and ``system`` carries the unsaved instructions.
    id: str | None = Field(default=None, max_length=256)
    # Current editor text. For an existing model this defaults to the stored
    # system prompt when the caller did not pass an unsaved draft.
    system: str | None = Field(default=None, max_length=20000)
    base_model_id: str | None = Field(default=None, max_length=256)
    context: ModelSuggestionContextForm | None = None
    count: int | None = Field(default=None, ge=1, le=MAX_SUGGESTIONS)


class ModelSuggestionConfirmForm(BaseModel):
    id: str = Field(min_length=1, max_length=256)
    preview_token: str = Field(min_length=1, max_length=4096)
    # Explicitly selected items; each is either a string or
    # {"content": ..., "title": [title, subtitle]}.
    selected: list[Any] = Field(min_length=1, max_length=MAX_SUGGESTIONS)


@router.post('/suggestions/preview')
async def preview_model_suggestions(
    request: Request,
    form_data: ModelSuggestionPreviewForm,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    """Generate a review-only list of opening questions via the task model."""
    model: ModelModel | None = None
    stored_system = ''
    context: dict[str, Any] = {}
    base_version: str | None = None
    base_model_id = form_data.base_model_id

    if form_data.id:
        model = await Models.get_model_by_id(form_data.id, db=db)
        if not model:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=ERROR_MESSAGES.NOT_FOUND,
            )
        # Only authors who may edit this assistant may preview its instructions.
        await require_model_write_access(model, user, db)

        stored_system = _model_system_prompt(model)
        context = {
            'name': model.name,
            'description': model.meta.description if model.meta else None,
            'locale': form_data.context.locale if form_data.context else None,
        }
        base_version = model.version_id
        base_model_id = form_data.base_model_id or model.base_model_id
    else:
        # Create flow: the author is drafting a new assistant. Require the
        # workspace model-creation permission, but there is no stored revision.
        if user.role != 'admin' and not await has_permission(
            user.id, 'workspace.models', await Config.get('user.permissions'), db=db
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ERROR_MESSAGES.UNAUTHORIZED,
            )
        if form_data.context is not None:
            context = form_data.context.model_dump(exclude_none=True)

    instruction = (form_data.system or '').strip() or stored_system.strip()
    if not instruction:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='Write the assistant system instructions before generating opening questions.',
        )

    # Resolve the configured task model using the same rules as the other
    # background task endpoints (admin TASK_MODEL / TASK_MODEL_EXTERNAL).
    models = await add_tether_model(request, user, base_model_id or form_data.id)
    # Local import to avoid a router-level import cycle.
    from open_webui.routers.tasks import get_task_model_generation_config

    default_model_id = base_model_id or (await Config.get('task.model.default')) or ''
    task_model_id, task_model_params = await get_task_model_generation_config(default_model_id, models)
    if not task_model_id or task_model_id not in models:
        configured_task_model = await Config.get('task.model.default')
        if configured_task_model and configured_task_model in models:
            task_model_id = configured_task_model
        else:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail='No task model is configured for opening-question suggestions.',
            )

    try:
        suggestions = await generate_opening_suggestions(
            instruction=instruction,
            context=context,
            count=form_data.count or MAX_SUGGESTIONS,
            model_id=task_model_id,
            request=request,
            user=user,
            task_model_params=task_model_params,
        )
    except SuggestionPreviewError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - controlled failure, no mutation
        log.warning('opening-question preview failed for model %s: %s', form_data.id, exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail='The configured task model failed to generate opening questions.',
        ) from exc

    token = issue_preview_token(
        model_id=form_data.id,
        instruction=instruction,
        stored_instruction=stored_system,
        version_id=base_version,
    )

    return {
        'preview_token': token,
        'model_id': form_data.id,
        'base_version': base_version,
        'instruction_hash': instruction_hash(instruction),
        'suggestions': suggestions,
        'count': len(suggestions),
    }


@router.post('/suggestions/confirm')
async def confirm_model_suggestions(
    request: Request,
    form_data: ModelSuggestionConfirmForm,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    """Persist exactly the author-selected preview suggestions.

    Re-validates the preview token, current write permission and the bound
    revision/instruction hash before writing. A stale preview (another
    author edited the assistant) yields 409; a revoked grant yields 403.
    """
    try:
        claims = read_preview_token(form_data.preview_token)
    except SuggestionPreviewError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if claims.get('mid') != form_data.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='This preview token belongs to a different assistant.',
        )

    model = await Models.get_model_by_id(form_data.id, db=db)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ERROR_MESSAGES.NOT_FOUND,
        )

    # Permission is re-checked at apply time: revocation after the preview
    # must block applying the old suggestions.
    await require_model_write_access(model, user, db)

    current_system = _model_system_prompt(model)

    # Revision binding: any persisted change by another author after the
    # preview invalidates it (the model row's version_id is the current
    # history production version and changes on every configuration save).
    if claims.get('ver') is not None and claims.get('ver') != model.version_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                'code': 'version_conflict',
                'message': 'This assistant was updated by another author after the preview. Generate a new preview.',
            },
        )

    # Instruction binding: the system instructions themselves must be unchanged.
    if claims.get('hs') is not None and claims.get('hs') != instruction_hash(current_system):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                'code': 'instruction_changed',
                'message': 'The system instructions were edited after this preview. Generate a new preview.',
            },
        )

    # Re-run the safety pipeline on the selected payload (the client may echo
    # arbitrary items); mask any credential echoes sourced from the current
    # instructions and deduplicate against the batch and stored entries.
    secret_values = set()
    try:
        from open_webui.utils.prompt_suggestions import extract_secret_values

        secret_values = extract_secret_values(current_system)
    except Exception:  # noqa: BLE001
        secret_values = set()

    try:
        additions = sanitize_selected(form_data.selected, secret_values=secret_values)
    except SuggestionPreviewError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not additions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail='No valid suggestions were selected.',
        )

    merged_suggestions = merge_suggestions(
        (model.meta.model_dump() if hasattr(model.meta, 'model_dump') else dict(model.meta or {})).get(
            'suggestion_prompts'
        ),
        additions,
    )

    meta_data = model.meta.model_dump() if hasattr(model.meta, 'model_dump') else dict(model.meta or {})
    meta_data['suggestion_prompts'] = merged_suggestions
    params_data = (
        model.params.model_dump() if hasattr(model.params, 'model_dump') else dict(model.params or {})
    )

    form = ModelForm(
        id=model.id,
        base_model_id=model.base_model_id,
        name=model.name,
        meta=ModelMeta.model_validate(meta_data),
        params=ModelParams.model_validate(params_data),
        is_active=model.is_active,
        commit_message='Add selected opening questions from AI preview',
    )

    try:
        updated = await Models.update_model_by_id(model.id, form, db=db, user_id=user.id)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception('confirm opening-question suggestions failed for %s', model.id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail='Could not save the selected opening questions.',
        ) from exc

    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ERROR_MESSAGES.NOT_FOUND,
        )

    await publish_event(
        request,
        EVENTS.MODEL_UPDATED,
        actor=user,
        subject_id=updated.id,
        data={'name': updated.name, 'suggestion_preview': True},
    )

    return {
        'model': model_response(updated),
        'added': additions,
        'suggestion_prompts': merged_suggestions,
        'count': len(merged_suggestions),
    }


# Get Model By Id


async def authorized_model_history(id, user, db):
    model = await Models.get_model_by_id(id, db=db)
    if not model:
        raise HTTPException(404, ERROR_MESSAGES.NOT_FOUND)
    if not (
        user.id == model.user_id
        or (user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL)
        or await AccessGrants.has_access(
            user_id=user.id, resource_type='model', resource_id=id, permission='write', db=db
        )
    ):
        raise HTTPException(403, ERROR_MESSAGES.ACCESS_PROHIBITED)
    return model


@router.get('/model/history', response_model=list[ModelHistoryResponse])
async def get_model_history(
    id: str,
    page: int = 1,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    await authorized_model_history(id, user, db)
    return await ModelHistories.get_history_by_model_id(id, page, db=db)


@router.get('/model/history/{history_id}', response_model=ModelHistoryModel)
async def get_model_history_entry(
    id: str,
    history_id: str,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    await authorized_model_history(id, user, db)
    entry = await ModelHistories.get_history_by_id(id, history_id, db=db)
    if not entry:
        raise HTTPException(404, 'Model version not found')
    return entry


@router.delete('/model/history/{history_id}', response_model=bool)
async def delete_model_history_entry(
    id: str,
    history_id: str,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    await authorized_model_history(id, user, db)
    if not await ModelHistories.delete_history_entry(id, history_id, db):
        raise HTTPException(404, 'Model version not found')
    return True


async def _verify_version_dependencies(request, form, user, db):
    from open_webui.models.functions import Functions
    from open_webui.models.knowledge import Knowledges
    from open_webui.models.notes import Notes
    from open_webui.models.skills import Skills
    from open_webui.routers.machines import list_machines
    from open_webui.routers.tools import get_tools

    async def require_resource(resource_type, resource_id, resource):
        if not resource or getattr(resource, 'is_active', True) is False:
            raise HTTPException(400, f'Referenced {resource_type} is unavailable: {resource_id}')
        if not (user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL) and resource.user_id != user.id:
            if not (
                await has_note_access(user.id, resource, 'read', db)
                if resource_type == 'note'
                else await AccessGrants.has_access(
                    user_id=user.id, resource_type=resource_type, resource_id=resource_id, permission='read', db=db
                )
            ):
                raise HTTPException(403, f'Referenced {resource_type} is not accessible: {resource_id}')

    if form.base_model_id:
        available = await get_all_models(request, user=user)
        if not any(model['id'] == form.base_model_id for model in available):
            raise HTTPException(400, 'The base model is unavailable.')
    for item in form.meta.knowledge or []:
        if not isinstance(item, dict) or not item.get('id') or item.get('legacy'):
            continue
        if item.get('type') == 'file':
            file = await Files.get_file_by_id(item['id'], db=db)
            if not file or not (user.role == 'admin' or await has_access_to_file(file.id, 'read', user, db=db)):
                raise HTTPException(400, 'A referenced knowledge file is missing or inaccessible.')
        elif item.get('type') == 'note':
            await require_resource('note', item['id'], await Notes.get_note_by_id(item['id'], db=db))
        else:
            await require_resource('knowledge', item['id'], await Knowledges.get_knowledge_by_id(item['id'], db=db))
    for skill_id in getattr(form.meta, 'skillIds', None) or []:
        await require_resource('skill', skill_id, await Skills.get_skill_by_id(skill_id, db=db))
    tool_ids = set(getattr(form.meta, 'toolIds', None) or [])
    if tool_ids:
        available_tools = {tool.id for tool in await get_tools(request, user=user, db=db)}
        if not tool_ids.issubset(available_tools):
            raise HTTPException(400, 'A referenced tool is missing or inaccessible.')
    for key in ('filterIds', 'defaultFilterIds', 'actionIds'):
        for function_id in getattr(form.meta, key, None) or []:
            function = await Functions.get_function_by_id(function_id, db=db)
            if not function or not function.is_active:
                raise HTTPException(400, f'A referenced function is unavailable: {function_id}')
    machine_id = getattr(form.meta, 'machineId', None) or getattr(form.meta, 'terminalId', None)
    if machine_id and machine_id not in {t['id'] for t in await list_machines(request, user=user)}:
        raise HTTPException(400, 'The referenced machine is missing or inaccessible.')


class ModelVersionForm(BaseModel):
    version_id: str


@router.post('/model/update/version', response_model=ModelModel)
async def set_model_version(
    request: Request,
    id: str,
    form_data: ModelVersionForm,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    model = await authorized_model_history(id, user, db)
    entry = await ModelHistories.get_history_by_id(id, form_data.version_id, db=db)
    if not entry:
        raise HTTPException(404, 'Model version not found')
    form = ModelForm(id=id, **deepcopy(entry.snapshot))
    # A missing historical controls key means an empty configuration, not "preserve current".
    form.params.model_fields_set.add('model_controls')
    if user.role != 'admin' and model.base_model_id and not form.base_model_id:
        raise HTTPException(403, ERROR_MESSAGES.ACCESS_PROHIBITED)
    await _check_model_controls(form, model, user, request)
    await _verify_version_dependencies(request, form, user, db)
    await _verify_images(form.meta, user, db)
    await _verify_voice_avatar(form.meta.voice_avatar, user, db)
    result = await Models.update_model_by_id(id, form, db=db, user_id=user.id, production_version_id=entry.id)
    if result is None:
        raise HTTPException(404, ERROR_MESSAGES.NOT_FOUND)
    await publish_event(
        request,
        EVENTS.MODEL_UPDATED,
        actor=user,
        subject_id=id,
        data={'name': result.name, 'version_id': result.version_id},
    )
    return model_response(result)


@router.get('/model/profile/image')
async def get_model_profile_image(
    request: Request,
    id: str,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    profile_image_url = None
    updated_at = None

    bypass_access_control = BYPASS_MODEL_ACCESS_CONTROL or (user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL)

    # First, check the database for regular models
    model_meta = await Models.get_model_meta_by_id(id, db=db)
    # As in the model list, a model without a row is visible to admins only.
    read_access = bypass_access_control or (not model_meta and user.role == 'admin')
    if model_meta:
        meta, model_user_id, model_updated_at = model_meta
        # Denied callers get the default image rather than an error, so model ids stay unprobeable.
        if (
            bypass_access_control
            or user.id == model_user_id
            or await AccessGrants.has_access(
                user_id=user.id,
                resource_type='model',
                resource_id=id,
                permission='read',
                db=db,
            )
        ):
            read_access = True
            profile_image_url = (meta or {}).get('profile_image_url')
            updated_at = model_updated_at

    # Fallback: check router models stored in config (not in the DB)
    if not profile_image_url:
        router_models = await Config.get('router.models', []) or []
        for router_model in router_models:
            if router_model.get('id') == id:
                router_meta = router_model.get('meta', {})
                if read_access:
                    profile_image_url = router_meta.get('profile_image_url')
                break

    if profile_image_url:
        if profile_image_url.startswith('http'):
            if ENABLE_PROFILE_IMAGE_URL_FORWARDING:
                return Response(
                    status_code=status.HTTP_302_FOUND,
                    headers={'Location': profile_image_url},
                )
            # When forwarding is disabled, fall through to the
            # default image to prevent client-side IP/UA/Referer
            # leaks via 302 redirect to external origins.
        elif profile_image_url.startswith('data:image'):
            try:
                header, base64_data = profile_image_url.split(',', 1)
                image_data = base64.b64decode(base64_data)
                media_type = header.split(';')[0].lstrip('data:').lower()

                # only serve known-safe raster types inline; reject SVG/unknown (can run script on our origin)
                if media_type not in PROFILE_IMAGE_ALLOWED_MIME_TYPES:
                    # LICENSE covers this Open WebUI fallback logo.
                    # Do not alter, remove, obscure, or replace it except as LICENSE permits:
                    # https://docs.openwebui.com/license.
                    return RedirectResponse(
                        url='/static/favicon.png',
                        status_code=status.HTTP_302_FOUND,
                    )

                headers = {
                    'Content-Disposition': 'inline',
                    'X-Content-Type-Options': 'nosniff',
                }
                if updated_at:
                    headers['ETag'] = f'"{updated_at}"'

                return Response(
                    content=image_data,
                    media_type=media_type,
                    headers=headers,
                )
            except Exception:
                pass
        elif profile_image_url.startswith('/api/v1/files/'):
            file = await Files.get_file_by_id(profile_image_url.split('/')[-2], db=db)
            media_type = (file.meta or {}).get('content_type') if file else None
            if media_type in PROFILE_IMAGE_ALLOWED_MIME_TYPES:
                return FileResponse(
                    await asyncio.to_thread(Storage.get_file, file.path),
                    media_type=media_type,
                    headers={'X-Content-Type-Options': 'nosniff', 'Cache-Control': 'no-cache'},
                )
        else:
            safe_static = _safe_static_redirect_path(profile_image_url)
            if safe_static:
                return RedirectResponse(
                    url=safe_static,
                    status_code=status.HTTP_302_FOUND,
                )

    # LICENSE covers this Open WebUI fallback logo.
    # Do not alter, remove, obscure, or replace it except as LICENSE permits:
    # https://docs.openwebui.com/license.
    return RedirectResponse(
        url='/static/favicon.png',
        status_code=status.HTTP_302_FOUND,
    )


# Toggle Model By Id


@router.post('/model/toggle', response_model=ModelResponse | None)
async def toggle_model_by_id(
    request: Request, id: str, user=Depends(get_verified_user), db: AsyncSession = Depends(get_async_session)
):
    model = await Models.get_model_by_id(id, db=db)
    if model:
        if (
            user.role == 'admin'
            or model.user_id == user.id
            or await AccessGrants.has_access(
                user_id=user.id,
                resource_type='model',
                resource_id=model.id,
                permission='write',
                db=db,
            )
        ):
            model = await Models.toggle_model_by_id(id, db=db)

            if model:
                await publish_event(
                    request,
                    EVENTS.MODEL_ENABLED if model.is_active else EVENTS.MODEL_DISABLED,
                    actor=user,
                    subject_id=model.id,
                    subject_type='model',
                    data={'name': model.name},
                )
                return model_response(model)
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=ERROR_MESSAGES.DEFAULT('Error updating function'),
                )
        else:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=ERROR_MESSAGES.UNAUTHORIZED,
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.NOT_FOUND,
        )


# Update Model By Id


@router.post('/model/update', response_model=ModelModel | None)
async def update_model_by_id(
    request: Request,
    form_data: ModelForm,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    """Update a workspace model's configuration."""
    model = await Models.get_model_by_id(form_data.id, db=db)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.NOT_FOUND,
        )

    if (
        model.user_id != user.id
        and not await AccessGrants.has_access(
            user_id=user.id,
            resource_type='model',
            resource_id=model.id,
            permission='write',
            db=db,
        )
        and user.role != 'admin'
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ERROR_MESSAGES.ACCESS_PROHIBITED,
        )

    await _verify_knowledge_file_access(
        getattr(form_data.meta, 'knowledge', None) if form_data.meta else None,
        user,
        db,
    )

    if 'base_model_id' not in form_data.model_fields_set:
        form_data.base_model_id = model.base_model_id
    if form_data.base_model_id == form_data.id:
        # Should never be stored: a model cannot be based on itself.
        form_data.base_model_id = None

    if user.role != 'admin' and model.base_model_id and not form_data.base_model_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.UNAUTHORIZED,
        )

    if 'profile_image_url' not in form_data.meta.model_fields_set:
        form_data.meta.profile_image_url = model.meta.profile_image_url

    if 'voice_avatar' not in form_data.meta.model_fields_set:
        form_data.meta.voice_avatar = model.meta.voice_avatar
    await _verify_voice_avatar(form_data.meta.voice_avatar, user, db, model.meta.voice_avatar)
    if 'background_image_url' not in form_data.meta.model_fields_set:
        form_data.meta.background_image_url = model.meta.background_image_url
    await _verify_images(form_data.meta, user, db, model.meta)

    await _check_model_controls(form_data, model, user, request)
    model = await Models.update_model_by_id(form_data.id, form_data, db=db, user_id=user.id)
    if model:
        await publish_event(
            request,
            EVENTS.MODEL_UPDATED,
            actor=user,
            subject_id=model.id,
            data={'name': model.name},
        )
    return model_response(model)


# Update Model Access By Id


class ModelAccessGrantsForm(BaseModel):
    id: str = Field(pattern=r'^\S+$')
    name: str | None = None
    access_grants: list[dict]


@router.post('/model/access/update', response_model=ModelModel | None)
async def update_model_access_by_id(
    request: Request,
    form_data: ModelAccessGrantsForm,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    model = await Models.get_model_by_id(form_data.id, db=db)

    # Non-preset models (e.g. direct Ollama/OpenAI models) may not have a DB
    # entry yet. Create a minimal one so access grants can be stored.
    if not model:
        if user.role != 'admin':
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=ERROR_MESSAGES.ACCESS_PROHIBITED,
            )
        model = await Models.insert_new_model(
            ModelForm(
                id=form_data.id,
                name=form_data.name or form_data.id,
                meta=ModelMeta(),
                params=ModelParams(),
            ),
            user.id,
            db=db,
        )
        if not model:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ERROR_MESSAGES.DEFAULT('Error creating model entry'),
            )

    if (
        model.user_id != user.id
        and not await AccessGrants.has_access(
            user_id=user.id,
            resource_type='model',
            resource_id=model.id,
            permission='write',
            db=db,
        )
        and user.role != 'admin'
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=ERROR_MESSAGES.ACCESS_PROHIBITED,
        )

    form_data.access_grants = await validate_access_grants(
        await Config.get('user.permissions'),
        user.id,
        user.role,
        form_data.access_grants,
        resource_type='model',
    )

    await AccessGrants.set_access_grants('model', form_data.id, form_data.access_grants, db=db)

    await Models.update_model_updated_at_by_id(form_data.id, db=db)

    model = await Models.get_model_by_id(form_data.id, db=db)
    await publish_event(
        request,
        EVENTS.MODEL_ACCESS_UPDATED,
        actor=user,
        subject_id=form_data.id,
    )
    return model_response(model)


# Delete Model By Id


@router.post('/model/delete', response_model=bool)
async def delete_model_by_id(
    request: Request,
    form_data: ModelIdForm,
    user=Depends(get_verified_user),
    db: AsyncSession = Depends(get_async_session),
):
    model = await Models.get_model_by_id(form_data.id, db=db)
    if not model:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.NOT_FOUND,
        )

    if (
        user.role != 'admin'
        and model.user_id != user.id
        and not await AccessGrants.has_access(
            user_id=user.id,
            resource_type='model',
            resource_id=model.id,
            permission='write',
            db=db,
        )
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=ERROR_MESSAGES.UNAUTHORIZED,
        )

    result = await Models.delete_model_by_id(form_data.id, db=db)
    if result:
        await publish_event(
            request,
            EVENTS.MODEL_DELETED,
            actor=user,
            subject_id=form_data.id,
            data={'name': model.name},
        )
    return result


@router.delete('/delete/all', response_model=bool)
async def delete_all_models(
    request: Request, user=Depends(get_admin_user), db: AsyncSession = Depends(get_async_session)
):
    result = await Models.delete_all_models(db=db)
    if result:
        await publish_event(request, EVENTS.MODEL_DELETED, actor=user, subject_type='model')
    return result
