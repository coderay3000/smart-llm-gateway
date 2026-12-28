from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    case,
    desc,
    func,
    select,
    text,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class RequestLog(Base):
    __tablename__ = "request_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    client_id: Mapped[str] = mapped_column(String(64), index=True)
    prompt_preview: Mapped[str] = mapped_column(String(200), default="")
    route: Mapped[str] = mapped_column(String(32), index=True)
    route_layer: Mapped[str] = mapped_column(String(64))
    route_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    provider: Mapped[str] = mapped_column(String(32), index=True)
    model: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(32), index=True)
    status_code: Mapped[int] = mapped_column(Integer, default=200)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)
    fallback_used: Mapped[bool] = mapped_column(Boolean, default=False)
    fallback_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    estimated_saved_usd: Mapped[float] = mapped_column(Float, default=0.0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "request_id": self.request_id,
            "client_id": self.client_id,
            "prompt_preview": self.prompt_preview,
            "route": self.route,
            "route_layer": self.route_layer,
            "route_confidence": self.route_confidence,
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "status_code": self.status_code,
            "cache_hit": self.cache_hit,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
            "estimated_saved_usd": self.estimated_saved_usd,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class DatabaseManager:
    def __init__(self, database_url: str):
        self.database_url = database_url
        self.engine: AsyncEngine | None = None
        self.session_factory: async_sessionmaker[AsyncSession] | None = None

    async def connect(self) -> bool:
        try:
            self.engine = create_async_engine(
                self.database_url,
                pool_pre_ping=True,
                future=True,
            )
            self.session_factory = async_sessionmaker(
                self.engine,
                expire_on_commit=False,
            )
            async with self.engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            return True
        except Exception:
            if self.engine is not None:
                await self.engine.dispose()
            self.engine = None
            self.session_factory = None
            return False

    async def ping(self) -> bool:
        if self.engine is None:
            return False
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def close(self) -> None:
        if self.engine is not None:
            await self.engine.dispose()
        self.engine = None
        self.session_factory = None

    async def log_request(self, data: dict) -> None:
        if self.session_factory is None:
            return
        try:
            async with self.session_factory() as session:
                session.add(RequestLog(**data))
                await session.commit()
        except Exception:
            return

    async def get_recent_logs(self, limit: int = 50) -> list[dict]:
        if self.session_factory is None:
            return []
        safe_limit = max(1, min(limit, 500))
        try:
            async with self.session_factory() as session:
                stmt = (
                    select(RequestLog)
                    .order_by(desc(RequestLog.id))
                    .limit(safe_limit)
                )
                rows = (await session.execute(stmt)).scalars().all()
                return [row.to_dict() for row in rows]
        except Exception:
            return []

    async def get_stats_summary(self) -> dict:
        empty = {
            "db_connected": False,
            "total_requests": 0,
            "cache_hits": 0,
            "cache_hit_rate_pct": 0.0,
            "fallbacks": 0,
            "rate_limited": 0,
            "errors": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "avg_latency_ms": 0.0,
            "total_estimated_cost_usd": 0.0,
            "total_estimated_saved_usd": 0.0,
            "estimated_savings_pct": 0.0,
            "by_route": {},
            "by_provider": {},
        }
        if self.session_factory is None:
            return empty

        try:
            async with self.session_factory() as session:
                agg_stmt = select(
                    func.count(RequestLog.id),
                    func.coalesce(
                        func.sum(case((RequestLog.cache_hit.is_(True), 1), else_=0)),
                        0,
                    ),
                    func.coalesce(
                        func.sum(case((RequestLog.fallback_used.is_(True), 1), else_=0)),
                        0,
                    ),
                    func.coalesce(
                        func.sum(case((RequestLog.status == "rate_limited", 1), else_=0)),
                        0,
                    ),
                    func.coalesce(
                        func.sum(case((RequestLog.status == "error", 1), else_=0)),
                        0,
                    ),
                    func.coalesce(func.sum(RequestLog.prompt_tokens), 0),
                    func.coalesce(func.sum(RequestLog.completion_tokens), 0),
                    func.coalesce(func.sum(RequestLog.total_tokens), 0),
                    func.coalesce(func.avg(RequestLog.latency_ms), 0.0),
                    func.coalesce(func.sum(RequestLog.estimated_cost_usd), 0.0),
                    func.coalesce(func.sum(RequestLog.estimated_saved_usd), 0.0),
                )
                row = (await session.execute(agg_stmt)).one()

                route_rows = (
                    await session.execute(
                        select(RequestLog.route, func.count(RequestLog.id)).group_by(
                            RequestLog.route
                        )
                    )
                ).all()
                provider_rows = (
                    await session.execute(
                        select(RequestLog.provider, func.count(RequestLog.id)).group_by(
                            RequestLog.provider
                        )
                    )
                ).all()

            total_req = int(row[0] or 0)
            cache_hits = int(row[1] or 0)
            cost_usd = float(row[9] or 0.0)
            saved_usd = float(row[10] or 0.0)
            baseline_usd = cost_usd + saved_usd

            return {
                "db_connected": True,
                "total_requests": total_req,
                "cache_hits": cache_hits,
                "cache_hit_rate_pct": (
                    round((cache_hits / total_req) * 100, 2) if total_req else 0.0
                ),
                "fallbacks": int(row[2] or 0),
                "rate_limited": int(row[3] or 0),
                "errors": int(row[4] or 0),
                "total_prompt_tokens": int(row[5] or 0),
                "total_completion_tokens": int(row[6] or 0),
                "total_tokens": int(row[7] or 0),
                "avg_latency_ms": round(float(row[8] or 0.0), 2),
                "total_estimated_cost_usd": round(cost_usd, 6),
                "total_estimated_saved_usd": round(saved_usd, 6),
                "estimated_savings_pct": (
                    round((saved_usd / baseline_usd) * 100, 2)
                    if baseline_usd > 0
                    else 0.0
                ),
                "by_route": {str(k): int(v) for k, v in route_rows},
                "by_provider": {str(k): int(v) for k, v in provider_rows},
            }
        except Exception:
            return empty