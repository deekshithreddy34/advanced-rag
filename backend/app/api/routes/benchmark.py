from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy.orm import Session

from app.db.session import get_db

from app.api.routes.document import (
    verify_knowledge_base
)

from app.services.benchmark import BenchmarkService

from app.schemas.benchmark import (
    BenchmarkDataset,
    BenchmarkDatasetResponse,
    BenchmarkRunRequest,
    BenchmarkRunResponse,
    BenchmarkResultResponse
)


router = APIRouter(
    prefix=(
        "/knowledge-bases/"
        "{knowledge_base_id}/benchmarks"
    ),
    tags=["Benchmarks"]
)


@router.post(
    "/datasets",
    response_model=BenchmarkDatasetResponse,
    status_code=201
)
def create_dataset(
    knowledge_base_id: UUID,
    data: BenchmarkDataset,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    try:

        return BenchmarkService.create_dataset(
            db,
            knowledge_base_id,
            data
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc


@router.get(
    "/datasets",
    response_model=list[BenchmarkDatasetResponse]
)
def list_datasets(
    knowledge_base_id: UUID,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    return BenchmarkService.list_datasets(
        db,
        knowledge_base_id
    )


@router.get(
    "/datasets/{dataset_id}",
    response_model=BenchmarkDatasetResponse
)
def get_dataset(
    knowledge_base_id: UUID,
    dataset_id: UUID,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    dataset = BenchmarkService.get_dataset(
        db,
        knowledge_base_id,
        dataset_id
    )

    if dataset is None:

        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    return dataset


@router.post(
    "/runs",
    response_model=BenchmarkRunResponse,
    status_code=201
)
def start_benchmark(
    knowledge_base_id: UUID,
    data: BenchmarkRunRequest,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    try:

        return BenchmarkService.start_run(
            db,
            knowledge_base_id,
            data
        )

    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc


@router.get(
    "/runs",
    response_model=list[BenchmarkRunResponse]
)
def list_runs(
    knowledge_base_id: UUID,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    return BenchmarkService.list_runs(
        db,
        knowledge_base_id
    )


@router.get(
    "/runs/{run_id}",
    response_model=BenchmarkRunResponse
)
def get_run(
    knowledge_base_id: UUID,
    run_id: UUID,
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    run = BenchmarkService.get_run(
        db,
        knowledge_base_id,
        run_id
    )

    if run is None:

        raise HTTPException(
            status_code=404,
            detail="Benchmark run not found"
        )

    return run


@router.get(
    "/runs/{run_id}/results",
    response_model=list[BenchmarkResultResponse]
)
def get_run_results(
    knowledge_base_id: UUID,
    run_id: UUID,
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db)
):

    verify_knowledge_base(
        db,
        knowledge_base_id
    )

    run = BenchmarkService.get_run(
        db,
        knowledge_base_id,
        run_id
    )

    if run is None:

        raise HTTPException(
            status_code=404,
            detail="Benchmark run not found"
        )

    return BenchmarkService.get_results(
        db=db,
        run_id=run_id,
        limit=limit,
        offset=offset
    )