"""Category listing from the active verified model manifest."""

from fastapi import APIRouter, Depends, HTTPException

from ..dependencies import get_active_runtime_service
from ..schemas.common import CategoriesResponse
from ..security.access import require_operator

router = APIRouter(tags=["categories"], dependencies=[Depends(require_operator)])


@router.get("/api/categories", response_model=CategoriesResponse, summary="List categories")
def list_categories(runtime=Depends(get_active_runtime_service)) -> CategoriesResponse:
    status = runtime.status()
    categories = runtime.categories
    if status.get("ready") is not True or not categories:
        raise HTTPException(status_code=503, detail="Active model categories are unavailable.")
    return CategoriesResponse(categories=list(categories))
