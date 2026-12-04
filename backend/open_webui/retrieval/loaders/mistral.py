import base64
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests
from langchain_core.documents import Document
from open_webui.env import ENABLE_FORWARD_USER_INFO_HEADERS, GLOBAL_LOG_LEVEL
from open_webui.utils.headers import include_user_info_headers

logging.basicConfig(stream=sys.stdout, level=GLOBAL_LOG_LEVEL)
log = logging.getLogger(__name__)

# Mistral OCR accepts PDF documents and raster images (PNG/JPEG and friends).
# Open WebUI only wires the formats whose request shape and validation we
# explicitly support here: PDF keeps the document_url path; PNG/JPEG use
# the image_url path. Format is always decided from the file *content* (magic
# bytes), never from the uploaded extension or the browser-supplied MIME, so
# a renamed/disguised file is handled according to what it actually is.
MISTRAL_OCR_SUPPORTED_EXTENSIONS: List[str] = ['pdf', 'png', 'jpg', 'jpeg']
MISTRAL_OCR_SUPPORTED_MIME_TYPES: List[str] = ['application/pdf', 'image/png', 'image/jpeg']

# Mistral OCR rejects inputs larger than 50 MiB. Enforce the same bound
# client-side so an oversized file fails fast with a clear error instead of
# burning an upload and receiving an opaque API rejection.
MISTRAL_OCR_MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024

_PDF_MAGIC = b'%PDF-'
_PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
_JPEG_MAGIC = b'\xff\xd8\xff'


@dataclass(frozen=True)
class DetectedDocument:
    """The actual document kind sniffed from the file's leading bytes."""

    kind: str  # 'pdf' | 'png' | 'jpeg'
    mime_type: str  # Canonical MIME used for the upload part and data URLs
    extension: str  # Canonical extension without a leading dot

    @property
    def is_image(self) -> bool:
        return self.kind in ('png', 'jpeg')

    @property
    def ocr_document_type(self) -> str:
        # The Mistral OCR API discriminator: documents use document_url,
        # raster images use image_url.
        return 'image_url' if self.is_image else 'document_url'


def detect_document_type(file_path: str) -> DetectedDocument:
    """
    Identify a file's real format from its magic bytes.

    Extension/MIME hints are deliberately ignored: screenshots are often
    renamed (e.g. a PNG saved as ``shot.pdf``) and browsers derive the
    Content-Type from the extension, so trusting either would label an
    image as a PDF and send the wrong OCR envelope.

    Raises ValueError when the content is not one of the supported formats.
    """
    try:
        with open(file_path, 'rb') as f:
            header = f.read(16)
    except OSError as e:
        raise FileNotFoundError(f'Unable to read file {file_path}: {e}') from e

    if header.startswith(_PDF_MAGIC):
        return DetectedDocument(kind='pdf', mime_type='application/pdf', extension='pdf')
    if header.startswith(_PNG_MAGIC):
        return DetectedDocument(kind='png', mime_type='image/png', extension='png')
    if header.startswith(_JPEG_MAGIC):
        return DetectedDocument(kind='jpeg', mime_type='image/jpeg', extension='jpg')

    file_name = os.path.basename(file_path)
    raise ValueError(
        f'Unsupported file format for Mistral OCR: "{file_name}" is not a recognizable '
        'PDF, PNG or JPEG file (content signature mismatch).'
    )


class MistralLoader:
    """
    Enhanced Mistral OCR loader.
    Loads documents and supported images through the Mistral OCR API.

    The input format is detected from file contents:
    - PDF  -> multipart upload as application/pdf, signed URL sent as
              ``document.document_url`` (the original PDF path).
    - PNG/JPEG -> multipart upload with the sniffed image MIME, signed URL
              (or base64 data URL) sent as ``document.image_url``.

    Validation (size, real format, OCR page count) raises instead of
    returning placeholder documents, so callers mark the file failed rather
    than indexing fake "successful" OCR text.

    Performance Optimizations:
    - Differentiated timeouts for different operations
    - Intelligent retry logic with exponential backoff
    - Enhanced error handling with retryable error classification
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        file_path: str,
        timeout: int = 300,  # 5 minutes default
        max_retries: int = 3,
        enable_debug_logging: bool = False,
        use_base64: bool = False,
        params: Optional[Dict[str, Any]] = None,
        user: Optional[Any] = None,
        mime_type: Optional[str] = None,
        max_file_size_bytes: Optional[int] = None,
    ):
        """
        Initializes the loader with enhanced features.

        Args:
            api_key: Your Mistral API key.
            file_path: The local path to the PDF/image file to process.
            timeout: Request timeout in seconds.
            max_retries: Maximum number of retry attempts.
            enable_debug_logging: Enable detailed debug logs.
            use_base64: Send the document as a data URL instead of uploading it first.
            params: Extra fields merged into the OCR request, overriding the defaults (e.g. model).
            user: The requesting user, forwarded to Mistral via user-info headers
                when ENABLE_FORWARD_USER_INFO_HEADERS is enabled.
            mime_type: The Content-Type supplied by the uploader (a hint only;
                the real format is sniffed from the file bytes).
            max_file_size_bytes: Optional admin-configured size cap. The effective
                limit is the smaller of this and Mistral's 50 MiB OCR limit.
        """
        if not api_key:
            raise ValueError('API key cannot be empty.')
        if not os.path.exists(file_path):
            raise FileNotFoundError(f'File not found at {file_path}')

        self.base_url = base_url.rstrip('/') if base_url else 'https://api.mistral.ai/v1'
        self.api_key = api_key
        self.file_path = file_path
        self.max_retries = max_retries
        self.debug = enable_debug_logging
        self.use_base64 = use_base64
        self.params = params or {}
        self.user = user
        # Uploader-declared MIME is kept for diagnostics only.
        self.declared_mime_type = mime_type

        # Precompute file info to avoid repeated filesystem calls.
        # This avoids multiple os.path.basename() and os.path.getsize() calls during processing
        self.file_name = os.path.basename(file_path)
        self.file_size = os.path.getsize(file_path)

        if self.file_size <= 0:
            raise ValueError(f'Mistral OCR cannot process an empty file: {self.file_name}')

        # Validate the real format before any network call. A disguised or
        # unknown file raises here so no request is ever sent and the caller
        # records a failed extraction instead of fake OCR output.
        self.document = detect_document_type(file_path)
        self.mime_type = self.document.mime_type

        self.max_file_size_bytes = MISTRAL_OCR_MAX_FILE_SIZE_BYTES
        if max_file_size_bytes and int(max_file_size_bytes) > 0:
            self.max_file_size_bytes = min(self.max_file_size_bytes, int(max_file_size_bytes))
        if self.file_size > self.max_file_size_bytes:
            raise ValueError(
                f'File "{self.file_name}" is {self.file_size} bytes, exceeding the '
                f'Mistral OCR size limit of {self.max_file_size_bytes} bytes '
                f'({self.max_file_size_bytes // (1024 * 1024)} MiB).'
            )

        log.info(
            'Mistral OCR input detected: %s as %s (%s bytes%s)',
            self.file_name,
            self.mime_type,
            self.file_size,
            f', declared MIME {mime_type}' if mime_type and mime_type != self.mime_type else '',
        )

        # Use separate timeouts for different operations.
        # This prevents long-running OCR operations from affecting quick operations
        # and improves user experience by failing fast on operations that should be quick
        self.upload_timeout = min(timeout, 120)  # Cap upload at 2 minutes - prevents hanging on large files
        self.url_timeout = 30  # URL requests should be fast - fail quickly if API is slow
        self.ocr_timeout = timeout  # OCR can take the full timeout - this is the heavy operation
        self.cleanup_timeout = 30  # Cleanup should be quick - don't hang on file deletion

        # Include User-Agent for API tracking and debugging.
        self.headers = {
            'Authorization': f'Bearer {self.api_key}',
            'User-Agent': 'OpenWebUI-MistralLoader/2.1',  # Helps API provider track usage
        }
        if self.user is not None and ENABLE_FORWARD_USER_INFO_HEADERS:
            self.headers = include_user_info_headers(self.headers, self.user)

    def _debug_log(self, message: str, *args) -> None:
        """
        PERFORMANCE OPTIMIZATION: Conditional debug logging for performance.

        Only processes debug messages when debug mode is enabled, avoiding
        string formatting overhead in production environments.
        """
        if self.debug:
            log.debug(message, *args)

    def _handle_response(self, response: requests.Response) -> Dict[str, Any]:
        """Checks response status and returns JSON content."""
        try:
            response.raise_for_status()  # Raises HTTPError for bad responses (4xx or 5xx)
            # Handle potential empty responses for certain successful requests (e.g., DELETE)
            if response.status_code == 204 or not response.content:
                return {}  # Return empty dict if no content
            return response.json()
        except requests.exceptions.HTTPError as http_err:
            log.error(f'HTTP error occurred: {http_err} - Response: {response.text}')
            raise
        except requests.exceptions.RequestException as req_err:
            log.error(f'Request exception occurred: {req_err}')
            raise
        except ValueError as json_err:  # Includes JSONDecodeError
            log.error(f'JSON decode error: {json_err} - Response: {response.text}')
            raise  # Re-raise after logging

    def _is_retryable_error(self, error: Exception) -> bool:
        """
        ENHANCEMENT: Intelligent error classification for retry logic.

        Determines if an error is retryable based on its type and status code.
        This prevents wasting time retrying errors that will never succeed
        (like authentication errors) while ensuring transient errors are retried.

        Retryable errors:
        - Network connection errors (temporary network issues)
        - Timeouts (server might be temporarily overloaded)
        - Server errors (5xx status codes - server-side issues)
        - Rate limiting (429 status - temporary throttling)

        Non-retryable errors:
        - Authentication errors (401, 403 - won't fix with retry)
        - Bad request errors (400 - malformed request / unsupported input)
        - Not found errors (404 - resource doesn't exist)
        """
        if isinstance(error, requests.exceptions.ConnectionError):
            return True  # Network issues are usually temporary
        if isinstance(error, requests.exceptions.Timeout):
            return True  # Timeouts might resolve on retry
        if isinstance(error, requests.exceptions.HTTPError):
            # Only retry on server errors (5xx) or rate limits (429)
            if hasattr(error, 'response') and error.response is not None:
                status_code = error.response.status_code
                return status_code >= 500 or status_code == 429
            return False
        return False  # All other errors are non-retryable

    def _retry_request_sync(self, request_func, *args, **kwargs):
        """
        ENHANCEMENT: Synchronous retry logic with intelligent error classification.

        Uses exponential backoff with jitter to avoid thundering herd problems.
        The wait time increases exponentially but is capped at 30 seconds to
        prevent excessive delays. Only retries errors that are likely to succeed
        on subsequent attempts.
        """
        for attempt in range(self.max_retries):
            try:
                return request_func(*args, **kwargs)
            except Exception as e:
                if attempt == self.max_retries - 1 or not self._is_retryable_error(e):
                    raise

                # Cap exponential backoff between retries.
                # Prevents overwhelming the server while ensuring reasonable retry delays
                wait_time = min((2**attempt) + 0.5, 30)  # Cap at 30 seconds
                log.warning(
                    f'Retryable error (attempt {attempt + 1}/{self.max_retries}): {e}. Retrying in {wait_time}s...'
                )
                time.sleep(wait_time)

    def _upload_file(self) -> str:
        """
        PERFORMANCE OPTIMIZATION: Enhanced file upload with streaming consideration.

        Uploads the file to Mistral for OCR processing. The multipart part's
        Content-Type is the MIME sniffed from the file contents (never hardcoded
        to application/pdf), so images are uploaded as image/png / image/jpeg.
        Uses context manager for file handling to ensure proper resource cleanup.
        """
        log.info('Uploading %s (%s) to Mistral API', self.file_name, self.mime_type)
        url = f'{self.base_url}/files'

        def upload_request():
            # Limit the file handle's lifetime with a context manager.
            # This ensures the file is closed immediately after reading, reducing memory usage
            with open(self.file_path, 'rb') as f:
                files = {'file': (self.file_name, f, self.mime_type)}
                data = {'purpose': 'ocr'}

                # NOTE: stream=False is required for this endpoint
                # The Mistral API doesn't support chunked uploads for this endpoint
                response = requests.post(
                    url,
                    headers=self.headers,
                    files=files,
                    data=data,
                    timeout=self.upload_timeout,  # Use specialized upload timeout
                    stream=False,  # Keep as False for this endpoint
                )

            return self._handle_response(response)

        try:
            response_data = self._retry_request_sync(upload_request)
            file_id = response_data.get('id')
            if not file_id:
                raise ValueError('File ID not found in upload response.')
            log.info('File uploaded successfully. File ID: %s', file_id)
            return file_id
        except Exception as e:
            log.error(f'Failed to upload file: {e}')
            raise

    def _get_signed_url(self, file_id: str) -> str:
        """Retrieves a temporary signed URL for the uploaded file."""
        log.info('Getting signed URL for file ID: %s', file_id)
        url = f'{self.base_url}/files/{file_id}/url'
        params = {'expiry': 1}
        signed_url_headers = {**self.headers, 'Accept': 'application/json'}

        def url_request():
            response = requests.get(url, headers=signed_url_headers, params=params, timeout=self.url_timeout)
            return self._handle_response(response)

        try:
            response_data = self._retry_request_sync(url_request)
            signed_url = response_data.get('url')
            if not signed_url:
                raise ValueError('Signed URL not found in response.')
            log.info('Signed URL received.')
            return signed_url
        except Exception as e:
            log.error(f'Failed to get signed URL: {e}')
            raise

    def _build_document(self, document_reference: str) -> Dict[str, str]:
        """
        Build the Mistral OCR ``document`` envelope for the detected format.

        PDF keeps the original contract: ``{"type": "document_url",
        "document_url": <signed URL or data URL>}``.

        Supported images use the image envelope: ``{"type": "image_url",
        "image_url": <signed URL or data URL>}``. Sending an image under
        ``document_url`` (or labelling it application/pdf) makes Mistral reject
        or misprocess the screenshot.
        """
        if self.document.is_image:
            return {'type': 'image_url', 'image_url': document_reference}
        return {'type': 'document_url', 'document_url': document_reference}

    def _process_ocr(self, document_reference: str) -> Dict[str, Any]:
        """Sends the document/reference to the OCR endpoint for processing."""
        log.info('Processing OCR via Mistral API (%s)', self.document.ocr_document_type)
        url = f'{self.base_url}/ocr'
        ocr_headers = {
            **self.headers,
            'Content-Type': 'application/json',
            'Accept': 'application/json',
        }
        payload = {
            'model': 'mistral-ocr-latest',
            'document': self._build_document(document_reference),
            'include_image_base64': False,
            **self.params,
        }

        def ocr_request():
            response = requests.post(url, headers=ocr_headers, json=payload, timeout=self.ocr_timeout)
            return self._handle_response(response)

        try:
            ocr_response = self._retry_request_sync(ocr_request)
            log.info('OCR processing done.')
            self._debug_log('OCR response: %s', ocr_response)
            return ocr_response
        except Exception as e:
            log.error(f'Failed during OCR processing: {e}')
            raise

    def _get_file_data_url(self) -> str:
        """Encode the file as a data URL using the sniffed actual MIME type."""
        with open(self.file_path, 'rb') as f:
            encoded_file = base64.b64encode(f.read()).decode('utf-8')
        return f'data:{self.mime_type};base64,{encoded_file}'

    def _delete_file(self, file_id: str) -> None:
        """Deletes the file from Mistral storage."""
        log.info('Deleting uploaded file ID: %s', file_id)
        url = f'{self.base_url}/files/{file_id}'

        try:
            response = requests.delete(url, headers=self.headers, timeout=self.cleanup_timeout)
            delete_response = self._handle_response(response)
            log.info('File deleted successfully: %s', delete_response)
        except Exception as e:
            # Log error but don't necessarily halt execution if deletion fails
            log.error(f'Failed to delete file ID {file_id}: {e}')

    def _validate_ocr_response(self, ocr_response: Any) -> List[Dict[str, Any]]:
        """
        Validate the OCR response's page structure and reported page count.

        Raises ValueError when the API returned no usable pages or an
        internally inconsistent page count. Such a response must not be turned
        into a "successful" indexed document.
        """
        if not isinstance(ocr_response, dict):
            raise ValueError(f'Mistral OCR returned an unexpected response type: {type(ocr_response).__name__}')

        pages_data = ocr_response.get('pages')
        if not isinstance(pages_data, list) or len(pages_data) == 0:
            raise ValueError('Mistral OCR response contains no pages (missing or empty "pages" list).')

        seen_indices = set()
        for position, page_data in enumerate(pages_data):
            if not isinstance(page_data, dict):
                raise ValueError(f'Mistral OCR page at position {position} is not a JSON object.')
            page_index = page_data.get('index')
            if page_index is None:
                raise ValueError(f'Mistral OCR page at position {position} is missing its "index".')
            if not isinstance(page_index, int) or isinstance(page_index, bool) or page_index < 0:
                raise ValueError(f'Mistral OCR page has an invalid index: {page_index!r}.')
            if page_index in seen_indices:
                raise ValueError(f'Mistral OCR response contains duplicate page index {page_index}.')
            seen_indices.add(page_index)
            if page_data.get('markdown') is None:
                raise ValueError(f'Mistral OCR page {page_index} is missing its "markdown" field.')

        usage_info = ocr_response.get('usage_info')
        reported_pages = usage_info.get('pages_processed') if isinstance(usage_info, dict) else None
        if isinstance(reported_pages, int) and not isinstance(reported_pages, bool):
            if reported_pages != len(pages_data):
                raise ValueError(
                    f'Mistral OCR page count mismatch: response lists {len(pages_data)} pages '
                    f'but usage_info.pages_processed reports {reported_pages}.'
                )

        return pages_data

    def _process_results(self, ocr_response: Dict[str, Any]) -> List[Document]:
        """Process OCR results into Document objects with enhanced metadata and memory efficiency."""
        pages_data = self._validate_ocr_response(ocr_response)

        documents = []
        total_pages = len(pages_data)
        skipped_pages = 0

        # Process pages in a memory-efficient way
        for page_data in pages_data:
            page_content = page_data.get('markdown')
            page_index = page_data.get('index')  # API uses 0-based index

            # Clean up content efficiently with early exit for empty content
            if isinstance(page_content, str):
                cleaned_content = page_content.strip()
            else:
                cleaned_content = str(page_content).strip()

            if not cleaned_content:
                skipped_pages += 1
                self._debug_log('Skipping empty page %s', page_index)
                continue

            # Create document with optimized metadata
            documents.append(
                Document(
                    page_content=cleaned_content,
                    metadata={
                        'page': page_index,  # 0-based index from API
                        'page_label': page_index + 1,  # 1-based label for convenience
                        'total_pages': total_pages,
                        'file_name': self.file_name,
                        'file_size': self.file_size,
                        'file_content_type': self.mime_type,
                        'processing_engine': 'mistral-ocr',
                        'content_length': len(cleaned_content),
                    },
                )
            )

        if skipped_pages > 0:
            log.info('Processed %s pages, skipped %s empty/invalid pages', len(documents), skipped_pages)

        if not documents:
            # Every returned page was blank or lacked markdown text. This is a
            # failed extraction for indexing purposes: raise so the file is
            # marked failed instead of storing a placeholder as OCR success.
            raise ValueError(
                f'Mistral OCR returned {total_pages} page(s) for "{self.file_name}" but none contained text.'
            )

        return documents

    def load(self) -> List[Document]:
        """
        Executes the full OCR workflow: validate input, upload, get URL,
        process OCR, validate pages, delete file.

        Returns:
            A list of Document objects, one for each non-empty processed page.

        Raises:
            ValueError for unsupported/oversized/empty input or invalid OCR
            responses, and requests exceptions for API/HTTP failures. Callers
            rely on these exceptions to mark the knowledge file as failed.
        """
        file_id = None
        start_time = time.time()

        try:
            if self.use_base64:
                document_reference = self._get_file_data_url()
                ocr_response = self._process_ocr(document_reference)
            else:
                # 1. Upload file (with the sniffed, correct content type)
                file_id = self._upload_file()

                # 2. Get Signed URL
                signed_url = self._get_signed_url(file_id)

                # 3. Process OCR (document_url for PDF, image_url for images)
                ocr_response = self._process_ocr(signed_url)

            # 4. Validate page count/structure and process results
            documents = self._process_results(ocr_response)

            total_time = time.time() - start_time
            log.info('Sync OCR workflow completed in %.2fs, produced %s documents', total_time, len(documents))

            return documents

        finally:
            # 5. Delete file (attempt even if prior steps failed after upload)
            if file_id:
                try:
                    self._delete_file(file_id)
                except Exception as del_e:
                    # Log deletion error, but don't overwrite the original error
                    log.error(f'Cleanup error: Could not delete file ID {file_id}. Reason: {del_e}')
