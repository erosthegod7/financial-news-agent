import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from src.models import (
    RawArticle,
    MarketImpactAnalysis,
    ImpactGrade,
    EventStatus,
    EventLineageRecord,
    ProvenanceLevel,
    NoveltyState,
    DirectionalStance,
    TimeHorizon,
    CausalChain,
    HardGates,
    SurgeLevel,
    RecommendationRecord,
)
from src.config import Settings, SourceConfig, WatchlistSettings, load_settings, load_sources
from src.ingestion.rss import fetch_all_sources
from src.ingestion.extractor import ArticleBodyExtractor
from src.storage.base import BaseStorage
from src.storage.sqlite import SQLiteStorage
from src.analysis.analyzer import MarketImpactAnalyzer
from src.analysis.corroborator import EventCorroborator
from src.analysis.surge import SurgeVelocityEngine
from src.analysis.trend import TrendEngine
from src.analysis.technical import TradingViewEngine
from src.analysis.verification import FactVerificationEngine
from src.analysis.novelty import NoveltyEngine
from src.analysis.decision_gate import TwoLayerGateEngine
from src.analysis.triage import is_economically_relevant
from src.ingestion.prefilter import NewsPreFilter, PreFilterConfig
from src.analysis.integer_triage import IntegerIndexTriageEngine, IntegerTriageConfig
from src.analysis.market_data import TradingViewMarketDataEngine, MarketDataConfig
from src.analysis.debate import DialecticDebateEngine, DebateConfig
from src.analysis.citation import CitationGroundingEngine, CitationConfig
from src.analysis.lifecycle import TickerQuotaTracker, TickerQuotaConfig, SignalLifecycleEngine
from src.notification.base import BaseNotifier
from src.notification.telegram import TelegramNotifier
from src.notification.discord import DiscordNotifier
from src.notification.console import ConsoleNotifier


logger = logging.getLogger(__name__)

GRADE_SEVERITY: Dict[ImpactGrade, int] = {
    ImpactGrade.LOW: 1,
    ImpactGrade.AVERAGE: 2,
    ImpactGrade.HIGH: 3,
    ImpactGrade.CRITICAL: 4,
}


@dataclass
class CycleSummary:
    """Execution summary of a news ingestion and analysis processing cycle."""
    fetched: int = 0
    new_unseen: int = 0
    analyzed: int = 0
    alerted: int = 0
    errors: int = 0
    top_catalysts: List[Any] = field(default_factory=list)

    @property
    def seen(self) -> int:
        """Alias for new_unseen articles evaluated during the cycle."""
        return self.new_unseen

    def __getitem__(self, item: str) -> Any:
        if item == "seen":
            return self.new_unseen
        try:
            return getattr(self, item)
        except AttributeError:
            raise KeyError(item)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fetched": self.fetched,
            "new_unseen": self.new_unseen,
            "seen": self.seen,
            "analyzed": self.analyzed,
            "alerted": self.alerted,
            "errors": self.errors,
        }


class Pipeline:
    """Coordinates end-to-end ingestion, deduplication, LLM impact analysis,
    alert notification dispatch, and article persistence.
    """

    def __init__(
        self,
        storage: Optional[BaseStorage] = None,
        analyzer: Optional[MarketImpactAnalyzer] = None,
        notifier: Optional[BaseNotifier] = None,
        corroborator: Optional[EventCorroborator] = None,
        surge_engine: Optional[SurgeVelocityEngine] = None,
        trend_engine: Optional[TrendEngine] = None,
        fact_verification_engine: Optional[FactVerificationEngine] = None,
        novelty_engine: Optional[NoveltyEngine] = None,
        gate_engine: Optional[TwoLayerGateEngine] = None,
        technical_engine: Optional[TradingViewEngine] = None,
        sources: Optional[List[SourceConfig]] = None,
        fetcher: Optional[Callable[[], List[RawArticle]]] = None,
        min_score: Optional[int] = None,
        min_confidence_score: Optional[int] = None,
        min_impact_grade: Optional[Union[ImpactGrade, str]] = None,
        alert_on_all: Optional[bool] = None,
        force: bool = False,
        settings: Optional[Settings] = None,
        watchlist: Optional[WatchlistSettings] = None,
        fetch_timeout: float = 15.0,
        batch_size_per_source: Optional[int] = None,
        max_article_age_minutes: Optional[int] = None,
        enable_fact_verification: Optional[bool] = None,
        extract_full_body: Optional[bool] = None,
        batch_notifications: Optional[bool] = None,
        enable_batch_triage: Optional[bool] = None,
        buy_opportunities_only: Optional[bool] = None,
        prefilter: Optional[NewsPreFilter] = None,
        integer_triage_engine: Optional[IntegerIndexTriageEngine] = None,
        market_data_engine: Optional[TradingViewMarketDataEngine] = None,
        debate_engine: Optional[DialecticDebateEngine] = None,
        citation_engine: Optional[CitationGroundingEngine] = None,
        quota_tracker: Optional[TickerQuotaTracker] = None,
        lifecycle_engine: Optional[SignalLifecycleEngine] = None,
    ) -> None:
        self.settings = settings
        self.force = force
        self.fetch_timeout = fetch_timeout
        self.fetcher = fetcher

        # Institutional optimization engines
        self.prefilter = prefilter if prefilter is not None else NewsPreFilter(
            PreFilterConfig(
                enabled=getattr(settings.prefilter, "enabled", True) if settings and hasattr(settings, "prefilter") else True,
                drop_sponsored=getattr(settings.prefilter, "drop_sponsored", True) if settings and hasattr(settings, "prefilter") else True,
                min_title_length=getattr(settings.prefilter, "min_title_length", 15) if settings and hasattr(settings, "prefilter") else 15,
            )
        )
        self.integer_triage_engine = integer_triage_engine if integer_triage_engine is not None else IntegerIndexTriageEngine()
        self.market_data_engine = market_data_engine if market_data_engine is not None else TradingViewMarketDataEngine(
            config=MarketDataConfig(
                enabled=getattr(settings.market_data, "enabled", True) if settings and hasattr(settings, "market_data") else True,
                fetch_timeout_sec=getattr(settings.market_data, "fetch_timeout_sec", 3.0) if settings and hasattr(settings, "market_data") else 3.0,
            )
        )
        self.debate_engine = debate_engine if debate_engine is not None else DialecticDebateEngine(
            config=DebateConfig(
                enabled=getattr(settings.debate, "enabled", True) if settings and hasattr(settings, "debate") else True,
                min_confidence_to_debate=getattr(settings.debate, "min_confidence_to_debate", 8) if settings and hasattr(settings, "debate") else 8,
            )
        )
        self.citation_engine = citation_engine if citation_engine is not None else CitationGroundingEngine(
            config=CitationConfig(
                enabled=getattr(settings.citation, "enabled", True) if settings and hasattr(settings, "citation") else True,
                auto_repair=getattr(settings.citation, "auto_repair", True) if settings and hasattr(settings, "citation") else True,
            )
        )
        self.quota_tracker = quota_tracker if quota_tracker is not None else TickerQuotaTracker(
            config=TickerQuotaConfig(
                enabled=getattr(settings.quota, "enabled", True) if settings and hasattr(settings, "quota") else True,
                max_alerts_per_ticker=getattr(settings.quota, "max_alerts_per_ticker", 2) if settings and hasattr(settings, "quota") else 2,
                rolling_window_hours=getattr(settings.quota, "rolling_window_hours", 6.0) if settings and hasattr(settings, "quota") else 6.0,
            )
        )
        self.lifecycle_engine = lifecycle_engine if lifecycle_engine is not None else SignalLifecycleEngine()

        # Batch triage screening toggle (low-token batch screening for catalyst candidates)
        if enable_batch_triage is not None:
            self.enable_batch_triage = bool(enable_batch_triage)
        elif settings is not None and getattr(settings, "filter", None) is not None and hasattr(settings.filter, "enable_batch_triage"):
            self.enable_batch_triage = bool(settings.filter.enable_batch_triage)
        else:
            self.enable_batch_triage = True

        # Buy opportunities only filter toggle (suppress avoid/short-only alerts)
        if buy_opportunities_only is not None:
            self.buy_opportunities_only = bool(buy_opportunities_only)
        elif settings is not None and getattr(settings, "filter", None) is not None and hasattr(settings.filter, "buy_opportunities_only"):
            self.buy_opportunities_only = bool(settings.filter.buy_opportunities_only)
        else:
            self.buy_opportunities_only = False

        # Fact verification toggle (disabled per user request)
        if enable_fact_verification is not None:
            self.enable_fact_verification = bool(enable_fact_verification)
        elif settings is not None and hasattr(settings.filter, "enable_fact_verification"):
            self.enable_fact_verification = bool(settings.filter.enable_fact_verification)
        else:
            self.enable_fact_verification = False

        # Watchlist resolution
        if watchlist is not None:
            self.watchlist = watchlist
        elif settings is not None and getattr(settings, "watchlist", None) is not None:
            self.watchlist = settings.watchlist
        else:
            self.watchlist = None

        self.corroborator = (
            corroborator
            if corroborator is not None
            else EventCorroborator(watchlist_settings=self.watchlist)
        )
        self.surge_engine = surge_engine if surge_engine is not None else SurgeVelocityEngine()
        self.trend_engine = trend_engine if trend_engine is not None else TrendEngine()

        # Batch size per source resolution (default to settings or 15)
        if batch_size_per_source is not None:
            self.batch_size_per_source = batch_size_per_source
        elif settings is not None and getattr(settings, "agent", None) is not None:
            self.batch_size_per_source = getattr(settings.agent, "batch_size_per_source", 15)
        else:
            self.batch_size_per_source = 15

        # Recency filter resolution (default to 15 minutes unless overridden or disabled)
        if max_article_age_minutes is not None:
            self.max_article_age_minutes = max_article_age_minutes
        elif settings is not None and getattr(settings, "agent", None) is not None:
            self.max_article_age_minutes = getattr(settings.agent, "max_article_age_minutes", 15)
        else:
            self.max_article_age_minutes = 15

        # Threshold resolution: min_score takes precedence over min_confidence_score
        if min_score is not None:
            self.min_confidence_score = min_score
        elif min_confidence_score is not None:
            self.min_confidence_score = min_confidence_score
        elif settings is not None:
            self.min_confidence_score = settings.filter.min_confidence_score
        else:
            self.min_confidence_score = 6

        # Severity threshold resolution
        if min_impact_grade is not None:
            if isinstance(min_impact_grade, str):
                self.min_impact_grade = ImpactGrade(min_impact_grade.upper())
            else:
                self.min_impact_grade = min_impact_grade
        elif settings is not None:
            self.min_impact_grade = settings.filter.min_impact_grade
        else:
            self.min_impact_grade = None

        # Alert bypass flag
        if alert_on_all is not None:
            self.alert_on_all = alert_on_all
        elif settings is not None:
            self.alert_on_all = settings.filter.alert_on_all
        else:
            self.alert_on_all = False

        # Ingestion sources
        if sources is not None:
            self.sources = sources
        elif settings is not None:
            self.sources = load_sources()
        else:
            self.sources = []

        # Storage subsystem
        if storage is not None:
            self.storage = storage
        elif settings is not None:
            self.storage = SQLiteStorage(settings.agent.database_path)
        else:
            self.storage = SQLiteStorage()

        # Analyzer subsystem
        if analyzer is not None:
            self.analyzer = analyzer
        elif settings is not None:
            self.analyzer = MarketImpactAnalyzer(
                settings.llm,
                fallback_on_error=True,
                watchlist_settings=self.watchlist,
            )
        else:
            self.analyzer = MarketImpactAnalyzer(
                fallback_on_error=True,
                watchlist_settings=self.watchlist,
            )

        # Notification subsystem
        if notifier is not None:
            self.notifier = notifier
        elif os.environ.get("DISCORD_WEBHOOK_URL", "").strip():
            # Discord webhook delivery takes priority when DISCORD_WEBHOOK_URL is set
            logger.info("Discord webhook configured - alerts will be posted to Discord.")
            self.notifier = DiscordNotifier(webhook_url=os.environ["DISCORD_WEBHOOK_URL"])
        elif settings is not None:
            if not getattr(settings.telegram, "is_configured", False):
                logger.info("[LOCAL MODE] Telegram not configured - using ConsoleNotifier (alerts will print to terminal).")
                self.notifier = ConsoleNotifier()
            else:
                self.notifier = TelegramNotifier(
                    bot_token=settings.telegram.bot_token,
                    chat_id=settings.telegram.chat_id,
                )
        else:
            self.notifier = ConsoleNotifier()

        # Batch notifications configuration (combine multiple opportunities from same cycle into 1 push)
        if batch_notifications is not None:
            self.batch_notifications = bool(batch_notifications)
        elif settings is not None and getattr(settings, "telegram", None) is not None and hasattr(settings.telegram, "batch_notifications"):
            self.batch_notifications = bool(settings.telegram.batch_notifications)
        elif isinstance(self.notifier, TelegramNotifier):
            self.batch_notifications = True
        else:
            self.batch_notifications = False

        # Technical Analysis subsystem (TradingView confluence)
        self.technical_engine = technical_engine if technical_engine is not None else TradingViewEngine()

        # Institutional Intelligence engines
        self.fact_verification_engine = (
            fact_verification_engine if fact_verification_engine is not None else FactVerificationEngine()
        )
        self.novelty_engine = novelty_engine if novelty_engine is not None else NoveltyEngine()
        self.gate_engine = gate_engine if gate_engine is not None else TwoLayerGateEngine()

        # Full-text body extraction engine for deep catalyst comprehension
        if extract_full_body is not None:
            self.extract_full_body = bool(extract_full_body)
        elif settings is not None and getattr(settings, "agent", None) is not None:
            self.extract_full_body = getattr(settings.agent, "extract_full_body", True)
        else:
            self.extract_full_body = True
        self.body_extractor = ArticleBodyExtractor()


    @classmethod
    def from_settings(
        cls,
        settings: Optional[Settings] = None,
        sources: Optional[List[SourceConfig]] = None,
        config_path: Optional[str] = None,
        sources_path: Optional[str] = None,
        **overrides: Any,
    ) -> "Pipeline":
        """Factory initializing a fully configured pipeline using file settings."""
        if settings is None:
            settings = load_settings(config_path)
        if sources is None:
            sources = load_sources(sources_path)
        return cls(
            settings=settings,
            sources=sources,
            **overrides,
        )

    def should_alert(self, analysis: MarketImpactAnalysis) -> bool:
        """Evaluate whether an analyzed article meets notification criteria.

        Enforces the Institutional Hard Gate Decision Engine:
        - Telegram notification is dispatched ONLY when:
          * analysis.status == EventStatus.OPPORTUNITY_CANDIDATE
          * (analysis.hard_gates is None or analysis.hard_gates.passes_all_gates)
          * analysis.confidence_score >= min_confidence_score (or alert_on_all)
          * analysis.impact_grade >= min_impact_grade (or alert_on_all)
        - Non-qualifying events (WATCHLIST, INFORMATIONAL, UNVERIFIED, NO_ACTION,
          or failed hard gates) are suppressed, recorded with alerted=False, and audited.
        """
        # 1. Two-Layer Gate: Check gate_verdict if present
        if getattr(analysis, "two_layer_gate", None) is not None:
            if analysis.two_layer_gate.gate_verdict != "ALERT" and not self.alert_on_all:
                logger.info(
                    "Alert suppressed: two_layer_gate verdict is '%s' (audit reason: %s)",
                    analysis.two_layer_gate.gate_verdict,
                    analysis.two_layer_gate.rejection_reason,
                )
                return False

        # 2. Hard Gate: Workflow Status
        if analysis.status != EventStatus.OPPORTUNITY_CANDIDATE:
            logger.info(
                "Alert suppressed: status '%s' is not %s (audit reason: non-qualifying event status)",
                analysis.status,
                EventStatus.OPPORTUNITY_CANDIDATE,
            )
            return False

        # 2. Hard Gate: Quality gating verification, novelty, and direct exposure
        if analysis.hard_gates is not None:
            if self.enable_fact_verification and not analysis.hard_gates.passes_all_gates:
                logger.info(
                    "Alert suppressed: hard gates failed [novel=%s, verified=%s, direct_exposure=%s] "
                    "(audit reason: quality gating criteria failed)",
                    analysis.hard_gates.is_novel,
                    analysis.hard_gates.is_verified,
                    analysis.hard_gates.has_direct_exposure,
                )
                return False
            elif not self.enable_fact_verification and not (analysis.hard_gates.is_novel and analysis.hard_gates.has_direct_exposure):
                logger.info(
                    "Alert suppressed: hard gates failed [novel=%s, direct_exposure=%s] "
                    "(audit reason: novelty or direct exposure failed)",
                    analysis.hard_gates.is_novel,
                    analysis.hard_gates.has_direct_exposure,
                )
                return False

        # 3. CLI Testing Override (bypasses threshold/materiality for valid OPPORTUNITY_CANDIDATE events)
        if self.alert_on_all:
            return True

        # 4. Materiality / Market moving requirement
        if not analysis.is_market_moving:
            logger.info("Alert suppressed: article evaluated as not market moving (audit reason: is_market_moving=False)")
            return False

        # 5. Confidence score threshold
        if self.min_confidence_score is not None:
            if analysis.confidence_score < self.min_confidence_score:
                logger.info(
                    "Alert suppressed: confidence score %d < threshold %d (audit reason: below min_confidence_score)",
                    analysis.confidence_score,
                    self.min_confidence_score,
                )
                return False

        # 6. Severity / impact grade threshold
        if self.min_impact_grade is not None:
            analysis_rank = GRADE_SEVERITY.get(analysis.impact_grade, 0)
            min_rank = GRADE_SEVERITY.get(self.min_impact_grade, 0)
            if analysis_rank < min_rank:
                logger.info(
                    "Alert suppressed: impact grade %s < threshold %s (audit reason: below min_impact_grade)",
                    analysis.impact_grade,
                    self.min_impact_grade,
                )
                return False

        # 7. Actionable buy opportunity requirement (suppress avoid/short-only alerts)
        if self.buy_opportunities_only:
            if not self.is_buy_opportunity(analysis):
                logger.info(
                    "Alert suppressed: catalyst represents an avoid/short positioning with no buy beneficiaries "
                    "(stance=%s, beneficiaries=%s, negatively_exposed=%s) "
                    "(audit reason: buy_opportunities_only=True)",
                    getattr(analysis.directional_stance, "value", str(analysis.directional_stance)),
                    getattr(analysis.causal_chain, "beneficiaries", []) if analysis.causal_chain else [],
                    getattr(analysis.causal_chain, "negatively_exposed", []) if analysis.causal_chain else [],
                )
                return False

        # 8. Ticker Fair-Share Quota
        if analysis.affected_tickers and not self.alert_on_all and getattr(self, "quota_tracker", None) is not None:
            for ticker in analysis.affected_tickers:
                allowed, reason = self.quota_tracker.check_quota(ticker, analysis.impact_grade)
                if not allowed:
                    logger.info("Alert suppressed for %s: ticker quota exceeded (%s)", ticker, reason)
                    return False

        return True

    def is_buy_opportunity(self, analysis: MarketImpactAnalysis) -> bool:
        """Determine whether an analysis qualifies as an actionable BUY opportunity.

        Returns False if the catalyst is purely an avoid, hedge, or short recommendation
        with no actionable long beneficiaries.
        """
        # 1. Explicit causal chain beneficiaries
        if analysis.causal_chain is not None:
            valid_beneficiaries = [
                b for b in (analysis.causal_chain.beneficiaries or [])
                if b and str(b).strip().upper() not in ("NONE", "NULL", "N/A", "")
            ]
            if valid_beneficiaries:
                return True

            # If causal chain is present and beneficiaries is empty,
            # but negatively exposed tickers exist -> purely avoid/hedge
            valid_negatives = [
                e for e in (analysis.causal_chain.negatively_exposed or [])
                if e and str(e).strip().upper() not in ("NONE", "NULL", "N/A", "")
            ]
            if valid_negatives:
                return False

        # 2. Check directional stance
        stance = getattr(analysis, "directional_stance", None)
        stance_val = (getattr(stance, "value", str(stance)) or "NEUTRAL").upper()

        if "BEAR" in stance_val:
            # Bearish stance with no explicit beneficiaries is an avoid/short candidate
            return False

        # 3. Check affected tickers for non-bearish stance
        valid_affected = [
            t for t in (analysis.affected_tickers or [])
            if t and str(t).strip().upper() not in ("NONE", "NULL", "N/A", "")
        ]
        if valid_affected:
            return True

        # 4. Check recommendation text if present
        rec = getattr(analysis, "recommendation", None)
        if rec:
            rec_lower = str(rec).lower()
            if any(w in rec_lower for w in ["buy", "accumulate", "favor", "overweight", "long", "opportunity"]):
                return True
            if any(w in rec_lower for w in ["avoid", "hedge", "short", "underweight", "caution", "reduce"]):
                return False

        return False

    def _record_delivered_recommendation(
        self, article: RawArticle, analysis: MarketImpactAnalysis
    ) -> None:
        """Persist individual recommendation tracking records for all buy beneficiaries upon Telegram alert delivery."""
        if not self.storage or not hasattr(self.storage, "record_recommendation"):
            return

        # Determine target buy tickers
        target_tickers: List[str] = []
        if analysis.causal_chain and analysis.causal_chain.beneficiaries:
            target_tickers.extend(analysis.causal_chain.beneficiaries)
        elif analysis.directional_stance in (DirectionalStance.BULLISH, "BULLISH"):
            target_tickers.extend(analysis.affected_tickers or getattr(analysis, "tickers", []))

        if not target_tickers:
            target_tickers.extend(analysis.affected_tickers or getattr(analysis, "tickers", []))

        # Deduplicate while preserving order
        seen_syms = set()
        clean_tickers: List[str] = []
        for t in target_tickers:
            sym = str(t).strip().upper()
            if not sym.startswith("$"):
                sym = f"${sym}"
            if sym not in seen_syms and len(sym) > 1:
                seen_syms.add(sym)
                clean_tickers.append(sym)

        if not clean_tickers:
            return

        # Build price lookup map from technicals
        price_map: Dict[str, float] = {}
        if analysis.technicals:
            for tech in analysis.technicals:
                if tech.symbol and tech.close_price is not None:
                    raw_s = str(tech.symbol).strip().upper()
                    price_map[raw_s] = tech.close_price
                    price_map[f"${raw_s}"] = tech.close_price
                    if raw_s.startswith("$"):
                        price_map[raw_s[1:]] = tech.close_price

        # Helper to lazily fetch price if missing
        tv_engine = None
        for sym in clean_tickers:
            initial_p = price_map.get(sym) or price_map.get(sym[1:])
            if initial_p is None:
                try:
                    if tv_engine is None:
                        from src.analysis.technical import TradingViewEngine
                        tv_engine = TradingViewEngine()
                    tech_sum = tv_engine.get_technical_summary(sym[1:] if sym.startswith("$") else sym)
                    if tech_sum and tech_sum.close_price is not None:
                        initial_p = tech_sum.close_price
                except Exception as p_err:
                    logger.debug("Failed live price lookup for recommendation %s: %s", sym, p_err)

            opp_score = 0.0
            if analysis.two_layer_gate and hasattr(analysis.two_layer_gate, "opportunity_score"):
                opp_score = float(analysis.two_layer_gate.opportunity_score or 0.0)

            rec_rec = RecommendationRecord(
                recommended_at=datetime.now(timezone.utc),
                ticker=sym,
                action="BUY",
                initial_price=initial_p,
                confidence_score=analysis.confidence_score,
                opportunity_score=opp_score,
                headline=article.title,
                source=article.source_name,
                article_hash=article.content_hash,
                event_id=analysis.event_id,
                latest_price=initial_p,
                return_pct=0.0 if initial_p is not None else None,
                status="OPEN",
            )
            try:
                self.storage.record_recommendation(rec_rec)
            except Exception as rec_err:
                logger.error("Failed recording recommendation for ticker %s: %s", sym, rec_err)

    def process_articles(self, articles: List[RawArticle]) -> CycleSummary:
        """Process a list of ingested articles through deduplication, analysis,
        alert dispatch, and persistence.
        """
        fetched_count = len(articles)
        if not articles:
            return CycleSummary(fetched=0, new_unseen=0, analyzed=0, alerted=0, errors=0)

        # 0. Noise Pre-filtering: Drop clickbait, sponsored PR wires, and malformed items
        if getattr(self, "prefilter", None) is not None:
            articles = [a for a in articles if not self.prefilter.is_noise(a)]

        # 1. Recency Filtering: discard articles older than max_article_age_minutes
        if self.max_article_age_minutes and self.max_article_age_minutes > 0:
            now_utc = datetime.now(timezone.utc)
            fresh_articles: List[RawArticle] = []
            stale_articles: List[RawArticle] = []
            for art in articles:
                if art.published_at is not None:
                    pub = (
                        art.published_at
                        if art.published_at.tzinfo is not None
                        else art.published_at.replace(tzinfo=timezone.utc)
                    )
                    age_min = (now_utc - pub).total_seconds() / 60.0
                    if age_min > self.max_article_age_minutes:
                        stale_articles.append(art)
                        continue
                fresh_articles.append(art)

            # Persist stale articles into SQLite so subsequent cycles skip them immediately
            if stale_articles and self.storage is not None:
                for stale in stale_articles:
                    try:
                        if not self.storage.is_article_seen(stale.content_hash):
                            self.storage.record_article(stale, alerted=False)
                    except Exception:
                        pass

            if stale_articles:
                logger.info(
                    "Filtered %d stale articles older than %d minutes; %d fresh articles remain.",
                    len(stale_articles),
                    self.max_article_age_minutes,
                    len(fresh_articles),
                )
            articles = fresh_articles

        # 2. Deduplication via SQLite
        if self.force:
            logger.info("Force mode active: evaluating all %d articles in the window (bypassing SQLite deduplication).", len(articles))
            unseen_articles = articles
        else:
            unseen_articles = self.storage.filter_unseen(articles)
        new_unseen_count = len(unseen_articles)

        analyzed_count = 0
        alerted_count = 0
        errors_count = 0
        top_catalysts: List[Tuple[RawArticle, MarketImpactAnalysis]] = []
        warranted_alerts: List[Tuple[RawArticle, MarketImpactAnalysis]] = []

        # 3. Multi-Source Event Clustering
        clusters = self.corroborator.cluster_articles(unseen_articles)

        # Batch triage screener: pre-screen multiple clusters with 1 low-token call
        candidate_cluster_indices = set(range(len(clusters)))
        if (
            getattr(self, "enable_batch_triage", True)
            and not self.alert_on_all
            and len(clusters) > 2
            and hasattr(self.analyzer, "screen_catalyst_candidates")
            and callable(self.analyzer.screen_catalyst_candidates)
        ):
            try:
                canonical_list = [c.canonical_article for c in clusters]
                wl_tickers = (
                    getattr(self.watchlist, "tickers", None)
                    if self.watchlist and getattr(self.watchlist, "enabled", True)
                    else None
                )
                wl_sectors = (
                    getattr(self.watchlist, "sectors", None)
                    if self.watchlist and getattr(self.watchlist, "enabled", True)
                    else None
                )
                candidate_cluster_indices = set(
                    self.analyzer.screen_catalyst_candidates(
                        canonical_list,
                        watchlist_tickers=wl_tickers,
                        watchlist_sectors=wl_sectors,
                    )
                )
                logger.info(
                    "Batch triage screener selected %d/%d clusters for deep LLM analysis (filtered %d routine headlines).",
                    len(candidate_cluster_indices),
                    len(clusters),
                    len(clusters) - len(candidate_cluster_indices),
                )
            except Exception as triage_err:
                logger.warning(
                    "Batch triage screener encountered error; falling back to analyzing all clusters: %s",
                    triage_err,
                )
                candidate_cluster_indices = set(range(len(clusters)))

        # 4. Iterate through candidate event clusters
        for cluster_idx, cluster in enumerate(clusters):
            canonical = cluster.canonical_article

            # Upfront noise filtering: detect and suppress zero-value syndicated noise releases before LLM
            if not self.alert_on_all and self.corroborator.is_noise_article(canonical):
                logger.info(
                    "Article '%s' identified upfront as syndicated noise release; skipping LLM analysis.",
                    canonical.title,
                )
                noise_analysis = MarketImpactAnalysis(
                    is_llm_analyzed=True,
                    is_market_moving=False,
                    confidence_score=1,
                    impact_grade=ImpactGrade.LOW,
                    affected_tickers=[],
                    affected_sectors=[],
                    summary=canonical.title[:200] if canonical.title else "Syndicated noise release",
                    catalyst_thesis="Syndicated noise release / zero-value PR; suppressed before LLM invocation.",
                    status=EventStatus.NO_ACTION,
                    directional_stance=DirectionalStance.NEUTRAL,
                    time_horizon=TimeHorizon.INTRADAY.value,
                    causal_chain=CausalChain(
                        event_facts=canonical.title[:200] if canonical.title else "Syndicated noise release",
                        economic_mechanism="Zero material economic transmission.",
                        affected_sectors=[],
                        beneficiaries=[],
                        negatively_exposed=[],
                        counterarguments="Syndicated commercial noise.",
                        invalidation_conditions="Official SEC filing or tier 1 breaking news.",
                    ),
                    hard_gates=HardGates(
                        is_novel=False,
                        is_verified=False,
                        has_direct_exposure=False,
                        passes_all_gates=False,
                    ),
                    recommendation="No action warranted on syndicated noise release.",
                    corroborating_sources=[canonical.source_name] if canonical.source_name else [],
                    corroboration_count=len(cluster.articles),
                    surge_level=SurgeLevel.NORMAL,
                )
                try:
                    self.storage.record_article(canonical, noise_analysis, alerted=False)
                    for secondary in cluster.articles:
                        if secondary.content_hash != canonical.content_hash:
                            self.storage.record_article(secondary, noise_analysis, alerted=False)
                except Exception as exc:
                    logger.error("Error recording noise article to storage: %s", exc)
                continue

            # Batch triage filtering: skip clusters that did not qualify as catalyst candidates
            if cluster_idx not in candidate_cluster_indices:
                logger.info(
                    "Cluster '%s' filtered out during low-token batch triage; skipping deep LLM analysis.",
                    canonical.title,
                )
                triage_analysis = MarketImpactAnalysis(
                    is_llm_analyzed=True,
                    is_market_moving=False,
                    confidence_score=3,
                    impact_grade=ImpactGrade.LOW,
                    affected_tickers=[],
                    affected_sectors=[],
                    summary=canonical.title[:200] if canonical.title else "Routine market news",
                    catalyst_thesis="Routine market news filtered during low-token batch triage screening.",
                    status=EventStatus.INFORMATIONAL,
                    directional_stance=DirectionalStance.NEUTRAL,
                    time_horizon=TimeHorizon.INTRADAY.value,
                    causal_chain=CausalChain(
                        event_facts=canonical.title[:200] if canonical.title else "Routine news",
                        economic_mechanism="No direct catalytic impact identified during batch triage.",
                        affected_sectors=[],
                        beneficiaries=[],
                        negatively_exposed=[],
                        counterarguments="Routine market news.",
                        invalidation_conditions="Material update or regulatory disclosure.",
                    ),
                    hard_gates=HardGates(
                        is_novel=False,
                        is_verified=True,
                        has_direct_exposure=False,
                        passes_all_gates=False,
                    ),
                    recommendation="Maintain observational stance. Routine news filtered during batch triage.",
                    corroborating_sources=[canonical.source_name] if canonical.source_name else [],
                    corroboration_count=len(cluster.articles),
                    surge_level=SurgeLevel.NORMAL,
                )
                try:
                    self.storage.record_article(canonical, triage_analysis, alerted=False)
                    for secondary in cluster.articles:
                        if secondary.content_hash != canonical.content_hash:
                            self.storage.record_article(secondary, triage_analysis, alerted=False)
                except Exception as exc:
                    logger.error("Error recording filtered triage article to storage: %s", exc)
                continue

            # Lineage search: extract informative title tokens and primary ticker candidate
            title_tokens = [w.lower() for w in re.findall(r"\b[A-Za-z]{3,}\b", canonical.title)]
            ticker_matches = re.findall(r"\$([A-Z]{1,5})\b", canonical.title)
            primary_ticker_cand = f"${ticker_matches[0]}" if ticker_matches else ""

            existing_lineage: Optional[EventLineageRecord] = None
            if hasattr(self.storage, "find_existing_event") and callable(self.storage.find_existing_event):
                try:
                    res = self.storage.find_existing_event(primary_ticker_cand, title_tokens)
                    if isinstance(res, EventLineageRecord):
                        existing_lineage = res
                except Exception as exc:
                    logger.debug("Error checking existing lineage for '%s': %s", canonical.title, exc)

            # Novelty Assessment
            novelty_state, nov_score, nov_rationale = self.novelty_engine.assess_novelty(
                canonical, existing_lineage
            )

            # Fact Verification & Source Provenance
            provenance, statements, fact_score, is_verified = self.fact_verification_engine.extract_and_verify_facts(
                canonical, cluster.articles
            )
            if not self.enable_fact_verification:
                is_verified = True

            # Stage 1 Economic Relevance Pre-filter (drop non-economic breaking noise early)
            if not is_economically_relevant(canonical):
                logger.info(
                    "Skipping non-economic general article '%s' from source '%s' (0 LLM tokens burned)",
                    canonical.title,
                    canonical.source_name,
                )
                continue

            # Deep Comprehension: Enrich canonical article with full text if missing or brief snippet
            if getattr(self, "extract_full_body", True) and canonical.url:
                if not canonical.content or len(canonical.content.strip()) < 250:
                    try:
                        extracted_body = self.body_extractor.extract_full_text(canonical.url, timeout=5.0)
                        if extracted_body and len(extracted_body.strip()) > len(canonical.content or ""):
                            canonical.content = extracted_body
                            logger.debug("Successfully enriched canonical article '%s' with full body (%d chars)", canonical.title, len(extracted_body))
                    except Exception as ext_err:
                        logger.debug("On-demand body extraction skipped for %s: %s", canonical.url, ext_err)

            try:
                analysis = self.analyzer.analyze(canonical)
            except Exception as exc:
                logger.error(
                    "Error analyzing article '%s' (%s): %s",
                    canonical.title,
                    canonical.url,
                    exc,
                    exc_info=True,
                )
                errors_count += 1
                continue

            # Populate institutional intelligence fields
            analysis.novelty_state = novelty_state
            analysis.provenance_level = provenance
            if existing_lineage and hasattr(existing_lineage, "event_id") and existing_lineage.event_id:
                analysis.event_id = existing_lineage.event_id
            else:
                analysis.event_id = f"evt_{abs(hash(canonical.title)) % 100000000}_{int(time.time())}"

            # Audit hard-gates against verification and novelty
            if analysis.hard_gates is not None:
                if self.enable_fact_verification and not is_verified:
                    analysis.hard_gates.is_verified = False
                    analysis.hard_gates.passes_all_gates = False
                elif not self.enable_fact_verification:
                    analysis.hard_gates.is_verified = True
                    analysis.hard_gates.passes_all_gates = bool(
                        analysis.hard_gates.is_novel and analysis.hard_gates.has_direct_exposure
                    )
                if novelty_state == NoveltyState.PRICED_IN_OR_RECYCLED:
                    analysis.hard_gates.is_novel = False
                    analysis.hard_gates.passes_all_gates = False

            # If fact verification is disabled and article was only demoted due to verification, promote to candidate
            if (
                not self.enable_fact_verification
                and analysis.status in (EventStatus.UNVERIFIED, EventStatus.WATCHLIST)
                and analysis.hard_gates is not None
                and analysis.hard_gates.passes_all_gates
                and analysis.is_market_moving
                and analysis.confidence_score >= self.min_confidence_score
                and (self.min_impact_grade is None or analysis.impact_grade >= self.min_impact_grade)
            ):
                analysis.status = EventStatus.OPPORTUNITY_CANDIDATE

            # If article was not analyzed by LLM (rate limit exhausted or credentials unavailable),
            # do not persist to DB/cache so it will be retried in the next polling cycle.
            if not getattr(analysis, "is_llm_analyzed", True) and not self.alert_on_all:
                logger.warning(
                    "Article '%s' (%s) was not analyzed by LLM (rate-limited / error); skipping storage persistence so it will be retried in the next cycle.",
                    canonical.title,
                    canonical.url,
                )
                continue

            analyzed_count += 1

            # Apply multi-source corroboration weights, validation boost & source tracking
            analysis = self.corroborator.corroborate_analysis(analysis, cluster)

            # Apply surge velocity detection
            surge_level = self.surge_engine.detect_surge(cluster)
            analysis = self.surge_engine.apply_surge_metadata(analysis, surge_level)

            # Enrich analysis with market trend & buzz metrics
            if self.storage is not None and self.trend_engine is not None:
                try:
                    analysis = self.trend_engine.enrich_analysis_with_trend(self.storage, analysis)
                except Exception as exc:
                    logger.warning(
                        "Error enriching analysis with trend metrics for '%s': %s",
                        canonical.title,
                        exc,
                    )

            # Record LLM observability and token usage telemetry
            if analysis.token_usage is not None and self.storage is not None:
                try:
                    self.storage.record_llm_metric(
                        content_hash=canonical.content_hash,
                        model_name=analysis.token_usage.model_name or "unknown",
                        prompt_tokens=analysis.token_usage.prompt_tokens,
                        completion_tokens=analysis.token_usage.completion_tokens,
                        total_tokens=analysis.token_usage.total_tokens,
                        cost_usd=analysis.token_usage.estimated_cost_usd,
                    )
                except Exception as exc:
                    logger.error(
                        "Error recording LLM telemetry for article '%s': %s",
                        canonical.title,
                        exc,
                        exc_info=True,
                    )

            # Noise filtering: detect and suppress zero-value syndicated noise releases
            if self.corroborator.is_noise_article(canonical):
                logger.info(
                    "Article '%s' identified as syndicated noise release; suppressing alert.",
                    canonical.title,
                )
                analysis.status = EventStatus.NO_ACTION
                analysis.is_market_moving = False

            # Watchlist matching & priority scoring boost
            if self.watchlist is not None and getattr(self.watchlist, "enabled", True):
                matched_items: List[str] = []
                watched_tickers = {
                    (t.strip().upper() if t.strip().upper().startswith("$") else f"${t.strip().upper()}")
                    for t in getattr(self.watchlist, "tickers", [])
                    if t and t.strip()
                }
                watched_sectors = {
                    s.strip().lower()
                    for s in getattr(self.watchlist, "sectors", [])
                    if s and s.strip()
                }

                # Candidate tickers
                candidate_tickers = list(analysis.affected_tickers or [])
                if analysis.causal_chain:
                    candidate_tickers.extend(analysis.causal_chain.beneficiaries or [])
                    candidate_tickers.extend(analysis.causal_chain.negatively_exposed or [])

                for ticker in candidate_tickers:
                    clean_t = str(ticker).strip().upper()
                    norm_t = clean_t if clean_t.startswith("$") else f"${clean_t}"
                    if norm_t in watched_tickers and norm_t not in matched_items:
                        matched_items.append(norm_t)

                # Candidate sectors
                candidate_sectors = list(analysis.affected_sectors or [])
                if analysis.causal_chain:
                    candidate_sectors.extend(analysis.causal_chain.affected_sectors or [])

                for sector in candidate_sectors:
                    clean_s = str(sector).strip()
                    if clean_s.lower() in watched_sectors and clean_s not in matched_items:
                        matched_items.append(clean_s)

                if matched_items:
                    analysis.is_watchlist_match = True
                    analysis.matched_watchlist_items = matched_items
                    boost = getattr(self.watchlist, "score_boost", 1)
                    new_score = min(10, analysis.confidence_score + boost)
                    analysis.confidence_score = new_score
                    if new_score >= 7 and analysis.impact_grade in (ImpactGrade.LOW, ImpactGrade.AVERAGE):
                        analysis.impact_grade = ImpactGrade.HIGH
                        analysis.is_market_moving = True

            # TradingView Technical Confluence check for candidate tickers
            confluence_mod = 0.0
            if getattr(self, "technical_engine", None) is not None:
                candidate_tickers: List[str] = []
                if analysis.causal_chain:
                    candidate_tickers.extend(analysis.causal_chain.beneficiaries[:2])
                    candidate_tickers.extend(analysis.causal_chain.negatively_exposed[:2])
                if not candidate_tickers and analysis.affected_tickers:
                    candidate_tickers.extend(analysis.affected_tickers[:2])

                seen_tech_syms = set()
                stance_val = (
                    analysis.directional_stance.value
                    if hasattr(analysis.directional_stance, "value")
                    else str(analysis.directional_stance)
                )
                for sym in candidate_tickers:
                    clean_sym = str(sym).strip().upper()
                    if clean_sym and clean_sym not in seen_tech_syms and clean_sym.startswith("$"):
                        seen_tech_syms.add(clean_sym)
                        try:
                            tech_info = self.technical_engine.get_technical_summary(
                                clean_sym, directional_stance=stance_val
                            )
                            if tech_info:
                                analysis.technicals.append(tech_info)
                        except Exception as tech_err:
                            logger.debug("TradingView technicals failed for %s: %s", clean_sym, tech_err)

                if analysis.technicals:
                    primary_tech = analysis.technicals[0]
                    try:
                        confluence_mod, _, _ = self.technical_engine.calculate_technical_confluence(
                            stance=stance_val,
                            rec=primary_tech.recommendation,
                            rsi=primary_tech.rsi,
                            close=primary_tech.close_price,
                            sma50=primary_tech.sma50,
                            sma200=primary_tech.sma200,
                        )
                    except Exception as c_err:
                        logger.debug("Error computing technical confluence: %s", c_err)
                        confluence_mod = 0.0

            # Two-Layer Decision Gate evaluation
            if analysis.four_d_sentiment is not None:
                gate_min_opp = float(self.min_confidence_score) if self.min_confidence_score is not None else 8.0
                gate_min_event = min(8.0, float(self.min_confidence_score)) if self.min_confidence_score is not None else 8.0
            else:
                gate_min_opp = (
                    (float(self.min_confidence_score) / 10.0) * 3.5
                    if self.min_confidence_score is not None
                    else 8.0
                )
                gate_min_event = 6.0

            # Strip non-tradeable ticker acronyms
            if analysis.affected_tickers and getattr(self, "prefilter", None) is not None:
                analysis.affected_tickers = self.prefilter.filter_tickers(analysis.affected_tickers)

            # Adversarial Dialectic Debate for high-conviction catalysts
            if getattr(self, "debate_engine", None) is not None and self.debate_engine.should_debate(analysis):
                try:
                    market_ctx_str = ""
                    if getattr(self, "market_data_engine", None) is not None and analysis.affected_tickers:
                        market_ctx_str = self.market_data_engine.format_prompt_context(analysis.affected_tickers)
                    verdict = self.debate_engine.conduct_debate(analysis, canonical, market_ctx_str)
                    analysis.confidence_score = verdict.net_conviction_score
                    if verdict.invalidation_triggers and analysis.causal_chain:
                        existing_c = analysis.causal_chain.counterarguments or ""
                        sep = " | " if existing_c else ""
                        analysis.causal_chain.counterarguments = f"{existing_c}{sep}Invalidation: {'; '.join(verdict.invalidation_triggers)}"
                except Exception as debate_err:
                    logger.debug("Debate engine skipped: %s", debate_err)

            # Factual citation & grounding verification
            if getattr(self, "citation_engine", None) is not None:
                body_to_verify = canonical.content or canonical.summary or ""
                cit_res = self.citation_engine.verify_grounding(analysis.catalyst_thesis, body_to_verify)
                if not cit_res.is_grounded and cit_res.unsupported_claims:
                    logger.info("Thesis figures uncorroborated by article text: %s", cit_res.unsupported_claims)
                    analysis.confidence_score = max(1, analysis.confidence_score - 1)

            gate_decision = self.gate_engine.evaluate_gates(
                analysis,
                min_event_quality=gate_min_event,
                min_opportunity_score=gate_min_opp,
                technical_confluence_boost=confluence_mod,
                enable_fact_verification=self.enable_fact_verification,
            )
            analysis.two_layer_gate = gate_decision

            # SQLite Event Lineage persistence
            if hasattr(self.storage, "record_event_lineage") and callable(self.storage.record_event_lineage):
                try:
                    primary_sym = (
                        analysis.affected_tickers[0]
                        if analysis.affected_tickers
                        else (
                            analysis.causal_chain.beneficiaries[0]
                            if analysis.causal_chain and analysis.causal_chain.beneficiaries
                            else (
                                analysis.causal_chain.negatively_exposed[0]
                                if analysis.causal_chain and analysis.causal_chain.negatively_exposed
                                else (primary_ticker_cand or None)
                            )
                        )
                    )
                    initial_p = None
                    if analysis.technicals and analysis.technicals[0].close_price is not None:
                        initial_p = analysis.technicals[0].close_price

                    lineage_rec = EventLineageRecord(
                        event_id=analysis.event_id,
                        title=canonical.title,
                        primary_ticker=primary_sym or None,
                        first_seen=existing_lineage.first_seen if isinstance(existing_lineage, EventLineageRecord) else (canonical.published_at or datetime.now(timezone.utc)),
                        last_updated=datetime.now(timezone.utc),
                        source_count=analysis.corroboration_count,
                        all_sources=analysis.corroborating_sources or [canonical.source_name],
                        event_quality_score=gate_decision.event_quality_score,
                        opportunity_score=gate_decision.opportunity_score,
                        status=gate_decision.gate_verdict,
                        directional_stance=stance_val,
                        initial_price=initial_p,
                    )
                    self.storage.record_event_lineage(lineage_rec)
                except Exception as lin_err:
                    logger.debug("Error recording event lineage: %s", lin_err)

            # Filtering & alert criteria (enforcing Hard Gate Decision Engine)
            alert_warranted = self.should_alert(analysis)
            alert_delivered = False

            if alert_warranted:
                if getattr(self, "batch_notifications", False):
                    warranted_alerts.append((canonical, analysis))
                else:
                    try:
                        alert_delivered = bool(self.notifier.send_alert(canonical, analysis))
                    except Exception as exc:
                        logger.error(
                            "Error dispatching notification for article '%s': %s",
                            canonical.title,
                            exc,
                            exc_info=True,
                        )
                        alert_delivered = False

                    if alert_delivered:
                        alerted_count += 1
                        self._record_delivered_recommendation(canonical, analysis)
                        if getattr(self, "quota_tracker", None) is not None and analysis.affected_tickers:
                            for sym in analysis.affected_tickers:
                                self.quota_tracker.record_alert(sym, analysis.impact_grade)
            else:
                logger.info(
                    "Article '%s' (%s) routed to storage without alert (status=%s, score=%d, alerted=False).",
                    canonical.title,
                    canonical.url,
                    analysis.status,
                    analysis.confidence_score,
                )

            # Record candidates for the executive investment bottom line
            if (
                alert_delivered
                or analysis.status == EventStatus.OPPORTUNITY_CANDIDATE
                or analysis.confidence_score >= 6
                or (
                    analysis.causal_chain is not None
                    and (analysis.causal_chain.beneficiaries or analysis.causal_chain.negatively_exposed)
                )
            ):
                top_catalysts.append((canonical, analysis))

            # Storage persistence:
            # 1. Record canonical article with actual alerted status
            try:
                self.storage.record_article(
                    canonical,
                    analysis,
                    alerted=alert_delivered,
                )
            except Exception as exc:
                logger.error(
                    "Error recording article '%s' to storage: %s",
                    canonical.title,
                    exc,
                    exc_info=True,
                )
                errors_count += 1

            # 2. Record all corroborating secondary articles with alerted=False to prevent re-analysis
            for secondary in cluster.articles:
                if secondary.content_hash != canonical.content_hash:
                    try:
                        self.storage.record_article(
                            secondary,
                            analysis,
                            alerted=False,
                        )
                    except Exception as exc:
                        logger.error(
                            "Error recording corroborating article '%s' to storage: %s",
                            secondary.title,
                            exc,
                            exc_info=True,
                        )

        # 5. Batch dispatching: combine qualified opportunities from this cycle into 1 unified push
        if getattr(self, "batch_notifications", False) and warranted_alerts:
            batch_success = False
            if hasattr(self.notifier, "send_batch_alerts") and callable(self.notifier.send_batch_alerts):
                try:
                    batch_success = bool(self.notifier.send_batch_alerts(warranted_alerts))
                except Exception as exc:
                    logger.error("Error dispatching batch notification: %s", exc, exc_info=True)
                    batch_success = False
            else:
                art, ana = warranted_alerts[0]
                try:
                    batch_success = bool(self.notifier.send_alert(art, ana))
                except Exception as exc:
                    logger.error("Error dispatching notification for '%s': %s", art.title, exc, exc_info=True)
                    batch_success = False

            if batch_success:
                alerted_count = len(warranted_alerts)
                for art, ana in warranted_alerts:
                    try:
                        self.storage.record_article(art, ana, alerted=True)
                    except Exception as exc:
                        logger.error("Error updating alerted status for '%s': %s", art.title, exc)
                    self._record_delivered_recommendation(art, ana)
                    if getattr(self, "quota_tracker", None) is not None and ana.affected_tickers:
                        for sym in ana.affected_tickers:
                            self.quota_tracker.record_alert(sym, ana.impact_grade)

        return CycleSummary(
            fetched=fetched_count,
            new_unseen=new_unseen_count,
            analyzed=analyzed_count,
            alerted=alerted_count,
            errors=errors_count,
            top_catalysts=top_catalysts,
        )

    def run_cycle(self, force: Optional[bool] = None) -> CycleSummary:
        """Execute a complete scan cycle across all configured sources."""
        if force is not None:
            self.force = force
        logger.info("Starting pipeline scan cycle across sources...")
        fetch_error = False
        batch_size = self.batch_size_per_source
        max_age = self.max_article_age_minutes
        try:
            if self.fetcher is not None:
                try:
                    articles = self.fetcher(
                        self.sources,
                        max_items_per_source=batch_size,
                        max_article_age_minutes=max_age,
                    )
                except TypeError:
                    try:
                        articles = self.fetcher(self.sources, max_items_per_source=batch_size)
                    except TypeError:
                        try:
                            articles = self.fetcher(self.sources)
                        except TypeError:
                            articles = self.fetcher()
            else:
                enable_etag = (
                    self.settings.agent.enable_etag_cache
                    if self.settings is not None and getattr(self.settings, "agent", None) is not None
                    else True
                )
                max_retries = (
                    getattr(self.settings.agent, "fetch_max_retries", 3)
                    if self.settings is not None and getattr(self.settings, "agent", None) is not None
                    else 3
                )
                retry_backoff = (
                    getattr(self.settings.agent, "fetch_retry_backoff", 1.0)
                    if self.settings is not None and getattr(self.settings, "agent", None) is not None
                    else 1.0
                )
                articles = fetch_all_sources(
                    self.sources,
                    timeout=self.fetch_timeout,
                    max_items_per_source=batch_size,
                    max_article_age_minutes=max_age,
                    storage=self.storage,
                    enable_etag_cache=enable_etag,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                )
        except Exception as exc:
            logger.error("Critical error during source ingestion: %s", exc, exc_info=True)
            articles = []
            fetch_error = True

        logger.info("Ingestion completed: %d raw articles fetched.", len(articles))
        summary = self.process_articles(articles)
        if fetch_error:
            summary.errors += 1

        logger.info(
            "Cycle finished: %d fetched, %d new/unseen, %d analyzed, %d alerted, %d errors.",
            summary.fetched,
            summary.new_unseen,
            summary.analyzed,
            summary.alerted,
            summary.errors,
        )
        if summary.alerted == 0:
            logger.info("No articles qualified for Telegram alerts in this scan cycle (0 alerts sent).")
        return summary

    def close(self) -> None:
        """Clean up storage connection and associated pipeline resources."""
        if hasattr(self.storage, "close") and callable(self.storage.close):
            self.storage.close()

    def __enter__(self) -> "Pipeline":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
