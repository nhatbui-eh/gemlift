"""Error memory: stores and retrieves past upgrade failures and verified fixes."""
import hashlib
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


class ErrorStore:
    """
    Stores failed upgrade attempts as searchable documents in ChromaDB.
    Verified fixes receive a scoring boost during retrieval.
    """

    def __init__(self, vector_store):
        self.vector_store = vector_store

    def _make_doc_text(self, library: str, from_version: str, to_version: str,
                       error_message: str, context_code: str,
                       fix_applied: str | None, fix_worked: bool) -> str:
        status = "VERIFIED WORKING" if fix_worked else "UNVERIFIED"
        return (
            f"UPGRADE ERROR — {library} {from_version} → {to_version}\n\n"
            f"ERROR:\n{error_message}\n\n"
            f"CODE CONTEXT:\n{context_code}\n\n"
            f"FIX APPLIED:\n{fix_applied or 'None yet'}\n\n"
            f"FIX STATUS: {status}"
        )

    def store_error(
        self,
        library: str,
        from_version: str,
        to_version: str,
        error_message: str,
        context_code: str = "",
        fix_applied: str | None = None,
        fix_worked: bool = False,
    ) -> str:
        """Store an upgrade error. Returns the error ID."""
        uid = hashlib.md5(
            f"{library}{from_version}{to_version}{error_message}".encode()
        ).hexdigest()

        doc_text = self._make_doc_text(
            library, from_version, to_version,
            error_message, context_code, fix_applied, fix_worked,
        )

        self.vector_store.upsert(
            ids=[uid],
            texts=[doc_text],
            metadatas=[{
                "library": library,
                "from_version": from_version,
                "to_version": to_version,
                "fix_worked": str(fix_worked),
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "type": "error_memory",
            }],
        )
        logger.info(
            "[ErrorStore] Stored %s for %s %s→%s",
            "verified fix" if fix_worked else "error",
            library, from_version, to_version,
        )
        return uid

    def confirm_fix(self, error_id: str, fix_text: str) -> None:
        """Upgrade an unverified error to a confirmed fix."""
        # Re-query by ID to get current document
        results = self.vector_store.query(
            query_text=error_id, n_results=1
        )
        # We'll just upsert with updated text by fetching via low-level collection
        # Use the internal chromadb collection directly
        col = self.vector_store._get_collection()
        existing = col.get(ids=[error_id])
        if not existing["documents"]:
            logger.warning("Error ID %s not found", error_id)
            return

        doc = existing["documents"][0]
        meta = existing["metadatas"][0]

        updated_doc = doc.replace(
            "FIX STATUS: UNVERIFIED", "FIX STATUS: VERIFIED WORKING"
        ).replace("FIX APPLIED:\nNone yet", f"FIX APPLIED:\n{fix_text}")

        updated_meta = {**meta, "fix_worked": "True"}

        col.upsert(ids=[error_id], documents=[updated_doc], metadatas=[updated_meta])
        logger.info("[ErrorStore] Confirmed fix for error %s", error_id)

    def search_similar(self, query: str, n_results: int = 4) -> list[dict]:
        """Search for past errors similar to the query."""
        return self.vector_store.query(query_text=query, n_results=n_results)
