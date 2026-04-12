"""
Performance Profiler Module

Track and analyze performance metrics for vision tools:
- Per-tool latency tracking
- Memory usage monitoring (RAM + GPU VRAM)
- Call frequency statistics
- Performance trending
- Bottleneck identification
- Optimization suggestions

Essential for production debugging and optimization.
"""

import gc
import json
import logging
import os
import statistics
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar('F', bound=Callable[..., Any])


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ToolMetrics:
    """Metrics for a single tool"""
    tool_name: str
    call_count: int = 0
    total_time_ms: float = 0.0
    min_time_ms: float = float('inf')
    max_time_ms: float = 0.0
    times: List[float] = field(default_factory=list)
    last_call_time: Optional[float] = None
    errors: int = 0
    memory_samples: List[float] = field(default_factory=list)
    gpu_memory_samples: List[float] = field(default_factory=list)
    
    @property
    def avg_time_ms(self) -> float:
        return self.total_time_ms / self.call_count if self.call_count > 0 else 0.0
    
    @property
    def std_time_ms(self) -> float:
        if len(self.times) < 2:
            return 0.0
        return statistics.stdev(self.times)
    
    @property
    def p50_time_ms(self) -> float:
        if not self.times:
            return 0.0
        return statistics.median(self.times)
    
    @property
    def p95_time_ms(self) -> float:
        if len(self.times) < 20:
            return self.max_time_ms
        sorted_times = sorted(self.times)
        idx = int(len(sorted_times) * 0.95)
        return sorted_times[idx]
    
    @property
    def success_rate(self) -> float:
        if self.call_count == 0:
            return 1.0
        return (self.call_count - self.errors) / self.call_count
    
    def to_dict(self) -> Dict:
        return {
            "tool_name": self.tool_name,
            "call_count": self.call_count,
            "avg_time_ms": round(self.avg_time_ms, 2),
            "min_time_ms": round(self.min_time_ms, 2) if self.min_time_ms != float('inf') else 0,
            "max_time_ms": round(self.max_time_ms, 2),
            "p50_time_ms": round(self.p50_time_ms, 2),
            "p95_time_ms": round(self.p95_time_ms, 2),
            "total_time_ms": round(self.total_time_ms, 2),
            "errors": self.errors,
            "success_rate": round(self.success_rate, 3),
        }


@dataclass  
class MemorySnapshot:
    """Memory usage snapshot"""
    timestamp: float
    ram_used_mb: float
    ram_available_mb: float
    gpu_used_mb: Optional[float] = None
    gpu_total_mb: Optional[float] = None
    
    def to_dict(self) -> Dict:
        return {
            "timestamp": datetime.fromtimestamp(self.timestamp).isoformat(),
            "ram_used_mb": round(self.ram_used_mb, 1),
            "ram_available_mb": round(self.ram_available_mb, 1),
            "gpu_used_mb": round(self.gpu_used_mb, 1) if self.gpu_used_mb else None,
            "gpu_total_mb": round(self.gpu_total_mb, 1) if self.gpu_total_mb else None,
        }


@dataclass
class PerformanceReport:
    """Complete performance report"""
    start_time: float
    end_time: float
    tool_metrics: Dict[str, ToolMetrics]
    memory_snapshots: List[MemorySnapshot]
    total_calls: int
    total_time_ms: float
    
    def get_slowest_tools(self, n: int = 5) -> List[Tuple[str, float]]:
        """Get n slowest tools by average time"""
        tools = [(name, m.avg_time_ms) for name, m in self.tool_metrics.items() if m.call_count > 0]
        return sorted(tools, key=lambda x: x[1], reverse=True)[:n]
    
    def get_most_called_tools(self, n: int = 5) -> List[Tuple[str, int]]:
        """Get n most frequently called tools"""
        tools = [(name, m.call_count) for name, m in self.tool_metrics.items()]
        return sorted(tools, key=lambda x: x[1], reverse=True)[:n]
    
    def get_error_prone_tools(self) -> List[Tuple[str, float]]:
        """Get tools with errors"""
        return [(name, m.success_rate) for name, m in self.tool_metrics.items() 
                if m.errors > 0]
    
    def to_dict(self) -> Dict:
        return {
            "duration_ms": (self.end_time - self.start_time) * 1000,
            "total_calls": self.total_calls,
            "total_time_ms": round(self.total_time_ms, 2),
            "tools": {name: m.to_dict() for name, m in self.tool_metrics.items() if m.call_count > 0},
            "slowest_tools": self.get_slowest_tools(),
            "most_called": self.get_most_called_tools(),
        }
    
    def to_markdown(self) -> str:
        """Generate markdown report"""
        lines = [
            "# Performance Report",
            f"Duration: {(self.end_time - self.start_time):.1f}s",
            f"Total Calls: {self.total_calls}",
            f"Total Time: {self.total_time_ms:.1f}ms",
            "",
            "## Slowest Tools (by avg)",
            "| Tool | Avg (ms) | Calls |",
            "|------|----------|-------|",
        ]
        
        for name, avg in self.get_slowest_tools(10):
            count = self.tool_metrics[name].call_count
            lines.append(f"| {name} | {avg:.1f} | {count} |")
        
        lines.extend(["", "## Most Called", "| Tool | Count |", "|------|-------|"])
        for name, count in self.get_most_called_tools(10):
            lines.append(f"| {name} | {count} |")
        
        return "\n".join(lines)


# =============================================================================
# PERFORMANCE PROFILER
# =============================================================================

class PerformanceProfiler:
    """
    Track performance metrics for vision tools.
    
    Example:
        profiler = PerformanceProfiler()
        
        # Profile a function
        @profiler.track("my_tool")
        def my_tool():
            ...
        
        # Or manual tracking
        with profiler.measure("my_tool"):
            ...
        
        # Get metrics
        metrics = profiler.get_metrics("my_tool")
        print(f"Avg: {metrics.avg_time_ms}ms")
        
        # Generate report
        report = profiler.generate_report()
    """
    
    def __init__(self, max_samples: int = 1000):
        self.max_samples = max_samples
        self._metrics: Dict[str, ToolMetrics] = {}
        self._memory_snapshots: List[MemorySnapshot] = []
        self._start_time = time.time()
        self._lock = threading.Lock()
        self._enabled = True
    
    def enable(self):
        """Enable profiling"""
        self._enabled = True
    
    def disable(self):
        """Disable profiling"""
        self._enabled = False
    
    def reset(self):
        """Reset all metrics"""
        with self._lock:
            self._metrics.clear()
            self._memory_snapshots.clear()
            self._start_time = time.time()
    
    def track(self, tool_name: str) -> Callable[[F], F]:
        """Decorator to track a function"""
        def decorator(func: F) -> F:
            @wraps(func)
            def wrapper(*args, **kwargs):
                if not self._enabled:
                    return func(*args, **kwargs)
                
                with self.measure(tool_name):
                    return func(*args, **kwargs)
            
            return wrapper  # type: ignore
        return decorator
    
    def measure(self, tool_name: str) -> "MeasurementContext":
        """Context manager for manual measurement"""
        return MeasurementContext(self, tool_name)
    
    def record_call(
        self,
        tool_name: str,
        duration_ms: float,
        success: bool = True,
        memory_mb: Optional[float] = None,
        gpu_memory_mb: Optional[float] = None,
    ):
        """Record a tool call"""
        with self._lock:
            if tool_name not in self._metrics:
                self._metrics[tool_name] = ToolMetrics(tool_name=tool_name)
            
            m = self._metrics[tool_name]
            m.call_count += 1
            m.total_time_ms += duration_ms
            m.min_time_ms = min(m.min_time_ms, duration_ms)
            m.max_time_ms = max(m.max_time_ms, duration_ms)
            m.last_call_time = time.time()
            
            if not success:
                m.errors += 1
            
            # Keep limited samples
            if len(m.times) < self.max_samples:
                m.times.append(duration_ms)
            
            if memory_mb is not None and len(m.memory_samples) < self.max_samples:
                m.memory_samples.append(memory_mb)
            
            if gpu_memory_mb is not None and len(m.gpu_memory_samples) < self.max_samples:
                m.gpu_memory_samples.append(gpu_memory_mb)
    
    def get_metrics(self, tool_name: str) -> Optional[ToolMetrics]:
        """Get metrics for a specific tool"""
        return self._metrics.get(tool_name)
    
    def get_all_metrics(self) -> Dict[str, ToolMetrics]:
        """Get all metrics"""
        return dict(self._metrics)
    
    def snapshot_memory(self) -> MemorySnapshot:
        """Take a memory snapshot"""
        ram_used, ram_available = self._get_ram_usage()
        gpu_used, gpu_total = self._get_gpu_usage()
        
        snapshot = MemorySnapshot(
            timestamp=time.time(),
            ram_used_mb=ram_used,
            ram_available_mb=ram_available,
            gpu_used_mb=gpu_used,
            gpu_total_mb=gpu_total,
        )
        
        with self._lock:
            self._memory_snapshots.append(snapshot)
            # Keep limited snapshots
            if len(self._memory_snapshots) > self.max_samples:
                self._memory_snapshots = self._memory_snapshots[-self.max_samples:]
        
        return snapshot
    
    def _get_ram_usage(self) -> Tuple[float, float]:
        """Get RAM usage in MB"""
        try:
            import psutil
            mem = psutil.virtual_memory()
            return mem.used / (1024 ** 2), mem.available / (1024 ** 2)
        except ImportError:
            return 0.0, 0.0
    
    def _get_gpu_usage(self) -> Tuple[Optional[float], Optional[float]]:
        """Get GPU VRAM usage in MB"""
        try:
            import torch
            if torch.cuda.is_available():
                used = torch.cuda.memory_allocated() / (1024 ** 2)
                total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                return used, total
        except:
            pass
        return None, None
    
    def generate_report(self) -> PerformanceReport:
        """Generate a performance report"""
        total_calls = sum(m.call_count for m in self._metrics.values())
        total_time = sum(m.total_time_ms for m in self._metrics.values())
        
        return PerformanceReport(
            start_time=self._start_time,
            end_time=time.time(),
            tool_metrics=dict(self._metrics),
            memory_snapshots=list(self._memory_snapshots),
            total_calls=total_calls,
            total_time_ms=total_time,
        )
    
    def get_summary(self) -> Dict[str, Any]:
        """Get quick summary"""
        report = self.generate_report()
        return {
            "total_calls": report.total_calls,
            "total_time_ms": round(report.total_time_ms, 2),
            "tools_tracked": len([m for m in self._metrics.values() if m.call_count > 0]),
            "slowest": report.get_slowest_tools(3),
            "most_called": report.get_most_called_tools(3),
        }


class MeasurementContext:
    """Context manager for measuring tool performance"""
    
    def __init__(self, profiler: PerformanceProfiler, tool_name: str):
        self.profiler = profiler
        self.tool_name = tool_name
        self.start_time = 0.0
        self.success = True
    
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration_ms = (time.perf_counter() - self.start_time) * 1000
        self.success = exc_type is None
        
        # Get memory
        mem_used, _ = self.profiler._get_ram_usage()
        gpu_used, _ = self.profiler._get_gpu_usage()
        
        self.profiler.record_call(
            self.tool_name,
            duration_ms,
            success=self.success,
            memory_mb=mem_used,
            gpu_memory_mb=gpu_used,
        )
        
        return False  # Don't suppress exceptions


# =============================================================================
# GPU MEMORY TRACKER
# =============================================================================

class GPUMemoryTracker:
    """
    Track GPU memory usage.
    
    Example:
        tracker = GPUMemoryTracker()
        
        print(f"VRAM: {tracker.get_used_mb():.0f}MB / {tracker.get_total_mb():.0f}MB")
        
        with tracker.track():
            # do something
            pass
        print(f"Peak: {tracker.peak_mb:.0f}MB")
    """
    
    def __init__(self):
        self._peak_mb = 0.0
        self._enabled = self._check_cuda()
    
    def _check_cuda(self) -> bool:
        """Check if CUDA is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    @property
    def is_available(self) -> bool:
        return self._enabled
    
    def get_used_mb(self) -> float:
        """Get currently used GPU memory in MB"""
        if not self._enabled:
            return 0.0
        try:
            import torch
            return torch.cuda.memory_allocated() / (1024 ** 2)
        except:
            return 0.0
    
    def get_total_mb(self) -> float:
        """Get total GPU memory in MB"""
        if not self._enabled:
            return 0.0
        try:
            import torch
            return torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        except:
            return 0.0
    
    def get_free_mb(self) -> float:
        """Get free GPU memory"""
        return self.get_total_mb() - self.get_used_mb()
    
    @property
    def peak_mb(self) -> float:
        """Get peak memory usage"""
        return self._peak_mb
    
    def reset_peak(self):
        """Reset peak tracking"""
        self._peak_mb = 0.0
        if self._enabled:
            try:
                import torch
                torch.cuda.reset_peak_memory_stats()
            except:
                pass
    
    def track(self) -> "GPUTrackingContext":
        """Context manager for tracking GPU memory"""
        return GPUTrackingContext(self)
    
    def get_status(self) -> Dict[str, Any]:
        """Get GPU status"""
        used = self.get_used_mb()
        total = self.get_total_mb()
        return {
            "available": self._enabled,
            "used_mb": round(used, 1),
            "total_mb": round(total, 1),
            "free_mb": round(total - used, 1),
            "utilization_pct": round(used / total * 100, 1) if total > 0 else 0,
        }


class GPUTrackingContext:
    """Context for GPU memory tracking"""
    
    def __init__(self, tracker: GPUMemoryTracker):
        self.tracker = tracker
        self.start_mb = 0.0
        self.end_mb = 0.0
    
    def __enter__(self):
        self.start_mb = self.tracker.get_used_mb()
        return self
    
    def __exit__(self, *args):
        self.end_mb = self.tracker.get_used_mb()
        self.tracker._peak_mb = max(self.tracker._peak_mb, self.end_mb)
    
    @property
    def delta_mb(self) -> float:
        return self.end_mb - self.start_mb


# =============================================================================
# OPTIMIZATION ADVISOR
# =============================================================================

class OptimizationAdvisor:
    """
    Provide optimization suggestions based on metrics.
    
    Example:
        advisor = OptimizationAdvisor()
        suggestions = advisor.analyze(profiler.generate_report())
        for s in suggestions:
            print(f"[{s['priority']}] {s['suggestion']}")
    """
    
    # Thresholds
    SLOW_TOOL_MS = 500
    VERY_SLOW_TOOL_MS = 2000
    HIGH_ERROR_RATE = 0.1
    HIGH_MEMORY_MB = 8000
    HIGH_GPU_UTILIZATION = 0.9
    
    def analyze(self, report: PerformanceReport) -> List[Dict[str, Any]]:
        """Analyze report and generate suggestions"""
        suggestions = []
        
        # Check slow tools
        for name, metrics in report.tool_metrics.items():
            if metrics.call_count == 0:
                continue
            
            if metrics.avg_time_ms > self.VERY_SLOW_TOOL_MS:
                suggestions.append({
                    "priority": "high",
                    "tool": name,
                    "issue": "very_slow",
                    "value": f"{metrics.avg_time_ms:.0f}ms avg",
                    "suggestion": f"Tool '{name}' is very slow ({metrics.avg_time_ms:.0f}ms). Consider caching, lazy loading, or using a lighter model.",
                })
            elif metrics.avg_time_ms > self.SLOW_TOOL_MS:
                suggestions.append({
                    "priority": "medium",
                    "tool": name,
                    "issue": "slow",
                    "value": f"{metrics.avg_time_ms:.0f}ms avg",
                    "suggestion": f"Tool '{name}' is slow ({metrics.avg_time_ms:.0f}ms). May impact user experience.",
                })
            
            # Check high variance
            if metrics.std_time_ms > metrics.avg_time_ms * 0.5 and metrics.call_count >= 5:
                suggestions.append({
                    "priority": "low",
                    "tool": name,
                    "issue": "high_variance",
                    "value": f"std={metrics.std_time_ms:.0f}ms",
                    "suggestion": f"Tool '{name}' has high variance. Performance may be inconsistent.",
                })
            
            # Check error rate
            if metrics.success_rate < (1 - self.HIGH_ERROR_RATE):
                suggestions.append({
                    "priority": "high",
                    "tool": name,
                    "issue": "high_errors",
                    "value": f"{(1-metrics.success_rate)*100:.1f}% errors",
                    "suggestion": f"Tool '{name}' has high error rate ({metrics.errors}/{metrics.call_count}). Investigate failures.",
                })
        
        # Overall suggestions
        if report.total_time_ms > 60000:  # > 1 minute total
            suggestions.append({
                "priority": "medium",
                "tool": "overall",
                "issue": "total_time",
                "value": f"{report.total_time_ms/1000:.1f}s",
                "suggestion": "High total processing time. Consider batching operations or parallel execution.",
            })
        
        # Sort by priority
        priority_order = {"high": 0, "medium": 1, "low": 2}
        suggestions.sort(key=lambda x: priority_order.get(x["priority"], 3))
        
        return suggestions
    
    def get_optimization_tips(self) -> List[str]:
        """General optimization tips"""
        return [
            "Use model caching to avoid repeated loading",
            "Resize images before processing to reduce memory",
            "Use 4-bit quantization for smaller models",
            "Enable torch.compile for 20-30% speedup",
            "Batch multiple queries when possible",
            "Use async processing for non-blocking operations",
            "Clear GPU cache between heavy operations",
            "Monitor GPU utilization with nvidia-smi",
        ]


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

PROFILER_TOOLS = [
    {
        "name": "get_performance_stats",
        "description": "Get performance statistics for vision tools.",
        "parameters": {
            "type": "object",
            "properties": {
                "tool_name": {
                    "type": "string",
                    "description": "Specific tool to get stats for (optional)"
                }
            },
            "required": []
        }
    },
    {
        "name": "get_memory_usage",
        "description": "Get current RAM and GPU memory usage.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "get_slowest_tools",
        "description": "Get the slowest vision tools by average execution time.",
        "parameters": {
            "type": "object",
            "properties": {
                "count": {
                    "type": "integer",
                    "description": "Number of tools to return",
                    "default": 5
                }
            },
            "required": []
        }
    },
    {
        "name": "get_optimization_suggestions",
        "description": "Get suggestions for optimizing vision tool performance.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "reset_profiler",
        "description": "Reset all performance tracking metrics.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
]


def get_profiler_tool_definitions() -> List[Dict]:
    """Get profiler tool definitions"""
    return PROFILER_TOOLS


# =============================================================================
# GLOBAL INSTANCES
# =============================================================================

_profiler: Optional[PerformanceProfiler] = None
_gpu_tracker: Optional[GPUMemoryTracker] = None
_advisor: Optional[OptimizationAdvisor] = None


def get_profiler() -> PerformanceProfiler:
    global _profiler
    if _profiler is None:
        _profiler = PerformanceProfiler()
    return _profiler


def get_gpu_tracker() -> GPUMemoryTracker:
    global _gpu_tracker
    if _gpu_tracker is None:
        _gpu_tracker = GPUMemoryTracker()
    return _gpu_tracker


def get_advisor() -> OptimizationAdvisor:
    global _advisor
    if _advisor is None:
        _advisor = OptimizationAdvisor()
    return _advisor


# Convenience functions
def track(tool_name: str):
    """Decorator to track tool performance"""
    return get_profiler().track(tool_name)


def measure(tool_name: str):
    """Context manager for measuring"""
    return get_profiler().measure(tool_name)


def get_stats(tool_name: Optional[str] = None) -> Dict:
    """Get performance stats"""
    if tool_name:
        metrics = get_profiler().get_metrics(tool_name)
        return metrics.to_dict() if metrics else {}
    return get_profiler().get_summary()


def get_memory() -> Dict:
    """Get memory usage"""
    profiler = get_profiler()
    snapshot = profiler.snapshot_memory()
    return snapshot.to_dict()


def get_suggestions() -> List[Dict]:
    """Get optimization suggestions"""
    report = get_profiler().generate_report()
    return get_advisor().analyze(report)
