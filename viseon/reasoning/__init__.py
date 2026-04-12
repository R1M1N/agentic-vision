"""
Chain-of-Thought Visual Reasoning Module

Advanced multi-step reasoning for complex visual understanding:
- Question decomposition into sub-problems
- Evidence gathering from visual observations
- Hypothesis generation and verification
- Confidence scoring at each step
- Self-correction and backtracking
- Uncertainty quantification
- Explainable reasoning traces

Enables the thinking model to reason deeply about visual content.
"""

import gc
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# =============================================================================
# ENUMS AND DATA CLASSES
# =============================================================================

class ReasoningStepType(Enum):
    """Types of reasoning steps"""
    OBSERVATION = "observation"      # Raw visual observation
    DECOMPOSITION = "decomposition"  # Breaking down the problem
    HYPOTHESIS = "hypothesis"        # Generating hypothesis
    EVIDENCE = "evidence"            # Gathering supporting evidence
    VERIFICATION = "verification"    # Testing hypothesis
    INFERENCE = "inference"          # Drawing conclusions
    SYNTHESIS = "synthesis"          # Combining observations
    CORRECTION = "correction"        # Self-correction
    CONCLUSION = "conclusion"        # Final answer


class ConfidenceLevel(Enum):
    """Confidence levels"""
    VERY_LOW = "very_low"      # < 0.2
    LOW = "low"                # 0.2 - 0.4
    MEDIUM = "medium"          # 0.4 - 0.6
    HIGH = "high"              # 0.6 - 0.8
    VERY_HIGH = "very_high"    # > 0.8
    
    @classmethod
    def from_score(cls, score: float) -> "ConfidenceLevel":
        if score < 0.2:
            return cls.VERY_LOW
        elif score < 0.4:
            return cls.LOW
        elif score < 0.6:
            return cls.MEDIUM
        elif score < 0.8:
            return cls.HIGH
        else:
            return cls.VERY_HIGH


class EvidenceType(Enum):
    """Types of evidence"""
    VISUAL = "visual"          # Seen in image
    TEXTUAL = "textual"        # Read from text on screen
    CONTEXTUAL = "contextual"  # Inferred from context
    SPATIAL = "spatial"        # Based on position/layout
    TEMPORAL = "temporal"      # Based on time/sequence
    SEMANTIC = "semantic"      # Based on meaning


@dataclass
class Evidence:
    """A piece of evidence supporting a reasoning step"""
    evidence_type: EvidenceType
    description: str
    confidence: float
    source_region: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h
    raw_observation: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "type": self.evidence_type.value,
            "description": self.description,
            "confidence": round(self.confidence, 3),
            "source_region": self.source_region,
        }


@dataclass
class ReasoningStep:
    """A single step in the reasoning chain"""
    step_id: int
    step_type: ReasoningStepType
    thought: str                    # The reasoning content
    confidence: float               # 0.0 - 1.0
    evidence: List[Evidence] = field(default_factory=list)
    sub_questions: List[str] = field(default_factory=list)
    depends_on: List[int] = field(default_factory=list)  # Step IDs this depends on
    timestamp: float = field(default_factory=time.time)
    is_corrected: bool = False
    correction_reason: Optional[str] = None
    
    @property
    def confidence_level(self) -> ConfidenceLevel:
        return ConfidenceLevel.from_score(self.confidence)
    
    def to_dict(self) -> Dict:
        return {
            "step_id": self.step_id,
            "type": self.step_type.value,
            "thought": self.thought,
            "confidence": round(self.confidence, 3),
            "confidence_level": self.confidence_level.value,
            "evidence_count": len(self.evidence),
            "evidence": [e.to_dict() for e in self.evidence],
            "depends_on": self.depends_on,
            "is_corrected": self.is_corrected,
        }


@dataclass  
class ReasoningChain:
    """Complete chain of reasoning"""
    chain_id: str
    question: str
    steps: List[ReasoningStep]
    final_answer: Optional[str]
    final_confidence: float
    total_time_ms: float
    was_self_corrected: bool = False
    correction_count: int = 0
    
    @property
    def step_count(self) -> int:
        return len(self.steps)
    
    @property
    def avg_confidence(self) -> float:
        if not self.steps:
            return 0.0
        return sum(s.confidence for s in self.steps) / len(self.steps)
    
    def get_trace(self) -> str:
        """Get human-readable reasoning trace"""
        lines = [f"Question: {self.question}", ""]
        
        for step in self.steps:
            prefix = f"[{step.step_type.value.upper()}]"
            conf = f"(conf: {step.confidence:.2f})"
            lines.append(f"{step.step_id}. {prefix} {step.thought} {conf}")
            
            if step.evidence:
                for e in step.evidence:
                    lines.append(f"   └─ Evidence: {e.description}")
            
            if step.is_corrected:
                lines.append(f"   ⟳ CORRECTED: {step.correction_reason}")
        
        lines.append("")
        lines.append(f"Answer: {self.final_answer}")
        lines.append(f"Confidence: {self.final_confidence:.2f} ({ConfidenceLevel.from_score(self.final_confidence).value})")
        
        return "\n".join(lines)
    
    def to_dict(self) -> Dict:
        return {
            "chain_id": self.chain_id,
            "question": self.question,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "final_confidence": round(self.final_confidence, 3),
            "confidence_level": ConfidenceLevel.from_score(self.final_confidence).value,
            "step_count": self.step_count,
            "avg_confidence": round(self.avg_confidence, 3),
            "total_time_ms": round(self.total_time_ms, 1),
            "was_self_corrected": self.was_self_corrected,
        }


@dataclass
class SubQuestion:
    """A decomposed sub-question"""
    question: str
    priority: int  # Lower = more important
    requires: List[str]  # Other sub-questions this depends on
    answer: Optional[str] = None
    confidence: float = 0.0


# =============================================================================
# CHAIN OF THOUGHT REASONER
# =============================================================================

class ChainOfThoughtReasoner:
    """
    Multi-step visual reasoning with confidence scoring.
    
    Example:
        reasoner = ChainOfThoughtReasoner()
        
        # Complex question requiring reasoning
        chain = reasoner.reason(
            image,
            "Is this person about to leave or just arriving?"
        )
        
        # Get reasoning trace
        print(chain.get_trace())
        
        # Check confidence
        if chain.final_confidence > 0.7:
            print(f"Answer: {chain.final_answer}")
    """
    
    MAX_STEPS = 15  # Prevent infinite loops
    CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence to conclude
    SELF_CORRECT_THRESHOLD = 0.3  # Below this, try self-correction
    
    def __init__(
        self,
        max_steps: int = MAX_STEPS,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        enable_self_correction: bool = True,
    ):
        self.max_steps = max_steps
        self.confidence_threshold = confidence_threshold
        self.enable_self_correction = enable_self_correction
        
        self._vlm = None
        self._step_counter = 0
        
    def _get_vlm(self):
        """Get VLM for analysis"""
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def reason(
        self,
        image: Image.Image,
        question: str,
        context: Optional[str] = None,
    ) -> ReasoningChain:
        """
        Perform multi-step reasoning to answer a question.
        
        Args:
            image: Visual input
            question: Question to answer
            context: Optional additional context
            
        Returns:
            Complete reasoning chain with answer and confidence
        """
        start_time = time.time()
        chain_id = f"chain_{int(start_time)}_{hashlib.md5(question.encode()).hexdigest()[:6]}"
        
        self._step_counter = 0
        steps: List[ReasoningStep] = []
        
        vlm = self._get_vlm()
        
        # Step 1: Initial observation
        obs_step = self._observe(image, question, vlm)
        steps.append(obs_step)
        
        # Step 2: Decompose question if complex
        sub_questions = self._decompose_question(question, obs_step.thought, vlm)
        if sub_questions:
            decomp_step = self._create_step(
                ReasoningStepType.DECOMPOSITION,
                f"Breaking down into sub-questions: {sub_questions}",
                0.9,
                depends_on=[obs_step.step_id],
            )
            decomp_step.sub_questions = sub_questions
            steps.append(decomp_step)
        
        # Step 3: Answer sub-questions and gather evidence
        sub_answers = {}
        for sq in sub_questions or [question]:
            evidence_step = self._gather_evidence(image, sq, steps, vlm)
            steps.append(evidence_step)
            sub_answers[sq] = evidence_step.thought
        
        # Step 4: Generate hypothesis
        hypothesis_step = self._generate_hypothesis(
            image, question, sub_answers, steps, vlm
        )
        steps.append(hypothesis_step)
        
        # Step 5: Verify hypothesis
        if hypothesis_step.confidence < 0.8:
            verify_step = self._verify_hypothesis(
                image, hypothesis_step.thought, steps, vlm
            )
            steps.append(verify_step)
        
        # Step 6: Self-correction if needed
        was_corrected = False
        if self.enable_self_correction:
            current_confidence = steps[-1].confidence
            if current_confidence < self.SELF_CORRECT_THRESHOLD:
                correction_step = self._self_correct(image, question, steps, vlm)
                if correction_step:
                    steps.append(correction_step)
                    was_corrected = True
        
        # Step 7: Synthesize final answer
        conclusion_step = self._synthesize_conclusion(
            image, question, steps, vlm
        )
        steps.append(conclusion_step)
        
        # Calculate final confidence
        final_confidence = self._calculate_chain_confidence(steps)
        
        chain = ReasoningChain(
            chain_id=chain_id,
            question=question,
            steps=steps,
            final_answer=conclusion_step.thought,
            final_confidence=final_confidence,
            total_time_ms=(time.time() - start_time) * 1000,
            was_self_corrected=was_corrected,
            correction_count=sum(1 for s in steps if s.is_corrected),
        )
        
        return chain
    
    def _create_step(
        self,
        step_type: ReasoningStepType,
        thought: str,
        confidence: float,
        evidence: Optional[List[Evidence]] = None,
        depends_on: Optional[List[int]] = None,
    ) -> ReasoningStep:
        """Create a reasoning step"""
        self._step_counter += 1
        return ReasoningStep(
            step_id=self._step_counter,
            step_type=step_type,
            thought=thought,
            confidence=confidence,
            evidence=evidence or [],
            depends_on=depends_on or [],
        )
    
    def _observe(
        self,
        image: Image.Image,
        question: str,
        vlm,
    ) -> ReasoningStep:
        """Initial observation of the image"""
        prompt = f"""Carefully observe this image to answer: "{question}"

Describe what you see that is relevant to the question. Be specific and detailed.
Rate your observation confidence from 0.0 to 1.0 at the end as [CONF: X.X]"""
        
        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        # Parse confidence
        confidence = self._parse_confidence(text)
        thought = self._remove_confidence_tag(text)
        
        step = self._create_step(
            ReasoningStepType.OBSERVATION,
            thought,
            confidence,
        )
        
        # Add visual evidence
        step.evidence.append(Evidence(
            evidence_type=EvidenceType.VISUAL,
            description="Direct observation of image",
            confidence=confidence,
            raw_observation=thought,
        ))
        
        return step
    
    def _decompose_question(
        self,
        question: str,
        observation: str,
        vlm,
    ) -> List[str]:
        """Decompose complex question into sub-questions"""
        prompt = f"""Given the question: "{question}"
And initial observation: "{observation[:500]}"

Does this question need to be broken down into simpler sub-questions?
If yes, list 2-4 sub-questions that would help answer the main question.
If no, respond with just "SIMPLE"

Format:
1. [sub-question]
2. [sub-question]
..."""
        
        # Use VLM as a language model (no image needed for decomposition)
        result = vlm.query(Image.new('RGB', (100, 100), (255, 255, 255)), prompt)
        text = result.answer or result.text
        
        if "SIMPLE" in text.upper() or len(text) < 20:
            return []
        
        # Parse sub-questions
        sub_questions = []
        for line in text.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                # Remove numbering
                if line[0].isdigit():
                    line = line.split('.', 1)[-1].strip()
                elif line.startswith('-'):
                    line = line[1:].strip()
                if line and len(line) > 5:
                    sub_questions.append(line)
        
        return sub_questions[:4]  # Max 4 sub-questions
    
    def _gather_evidence(
        self,
        image: Image.Image,
        question: str,
        previous_steps: List[ReasoningStep],
        vlm,
    ) -> ReasoningStep:
        """Gather evidence for a question"""
        context = "\n".join([
            f"Previous: {s.thought[:100]}" 
            for s in previous_steps[-3:]
        ])
        
        prompt = f"""For the question: "{question}"
Context: {context[:300]}

Look at the image and gather specific evidence. List what you observe that supports or contradicts answering this question.
Be precise and reference specific visual elements.
Rate confidence [CONF: X.X]"""
        
        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        confidence = self._parse_confidence(text)
        thought = self._remove_confidence_tag(text)
        
        step = self._create_step(
            ReasoningStepType.EVIDENCE,
            thought,
            confidence,
            depends_on=[s.step_id for s in previous_steps[-2:]],
        )
        
        # Parse evidence from response
        evidence = self._extract_evidence(thought)
        step.evidence.extend(evidence)
        
        return step
    
    def _generate_hypothesis(
        self,
        image: Image.Image,
        question: str,
        sub_answers: Dict[str, str],
        previous_steps: List[ReasoningStep],
        vlm,
    ) -> ReasoningStep:
        """Generate hypothesis based on evidence"""
        evidence_summary = "\n".join([
            f"- {e.description}"
            for s in previous_steps
            for e in s.evidence[:2]
        ])
        
        sub_answer_text = "\n".join([
            f"Q: {q}\nA: {a[:100]}"
            for q, a in list(sub_answers.items())[:3]
        ])
        
        prompt = f"""Question: "{question}"

Evidence gathered:
{evidence_summary[:500]}

Sub-answers:
{sub_answer_text[:400]}

Based on this evidence, what is your hypothesis for answering the main question?
Explain your reasoning step by step.
Rate confidence [CONF: X.X]"""
        
        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        confidence = self._parse_confidence(text)
        thought = self._remove_confidence_tag(text)
        
        return self._create_step(
            ReasoningStepType.HYPOTHESIS,
            thought,
            confidence,
            depends_on=[s.step_id for s in previous_steps],
        )
    
    def _verify_hypothesis(
        self,
        image: Image.Image,
        hypothesis: str,
        previous_steps: List[ReasoningStep],
        vlm,
    ) -> ReasoningStep:
        """Verify the hypothesis against the image"""
        prompt = f"""Hypothesis to verify: "{hypothesis[:400]}"

Look at the image again critically. Does the visual evidence support or contradict this hypothesis?
- What confirms it?
- What contradicts it?
- Any alternative explanations?

Rate your verification confidence [CONF: X.X]"""
        
        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        confidence = self._parse_confidence(text)
        thought = self._remove_confidence_tag(text)
        
        step = self._create_step(
            ReasoningStepType.VERIFICATION,
            thought,
            confidence,
            depends_on=[previous_steps[-1].step_id] if previous_steps else [],
        )
        
        # Add verification evidence
        if "confirms" in thought.lower() or "supports" in thought.lower():
            step.evidence.append(Evidence(
                evidence_type=EvidenceType.VISUAL,
                description="Visual evidence supports hypothesis",
                confidence=confidence,
            ))
        elif "contradicts" in thought.lower() or "does not" in thought.lower():
            step.evidence.append(Evidence(
                evidence_type=EvidenceType.VISUAL,
                description="Visual evidence contradicts hypothesis",
                confidence=1.0 - confidence,
            ))
        
        return step
    
    def _self_correct(
        self,
        image: Image.Image,
        question: str,
        previous_steps: List[ReasoningStep],
        vlm,
    ) -> Optional[ReasoningStep]:
        """Attempt self-correction when confidence is low"""
        reasoning_trace = "\n".join([
            f"{s.step_id}. [{s.step_type.value}] {s.thought[:80]}... (conf: {s.confidence:.2f})"
            for s in previous_steps[-4:]
        ])
        
        prompt = f"""Question: "{question}"

Previous reasoning (low confidence):
{reasoning_trace}

The current confidence is low. Please:
1. Identify what might be wrong with the reasoning
2. Look at the image again with fresh eyes
3. Propose a correction or alternative interpretation

What did we miss or get wrong? Rate confidence [CONF: X.X]"""
        
        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        confidence = self._parse_confidence(text)
        thought = self._remove_confidence_tag(text)
        
        # Only accept correction if it improves confidence
        if confidence > max(s.confidence for s in previous_steps[-3:]):
            step = self._create_step(
                ReasoningStepType.CORRECTION,
                thought,
                confidence,
                depends_on=[s.step_id for s in previous_steps],
            )
            step.is_corrected = True
            step.correction_reason = "Low confidence triggered re-evaluation"
            return step
        
        return None
    
    def _synthesize_conclusion(
        self,
        image: Image.Image,
        question: str,
        steps: List[ReasoningStep],
        vlm,
    ) -> ReasoningStep:
        """Synthesize final conclusion from all steps"""
        key_findings = []
        for step in steps:
            if step.step_type in [
                ReasoningStepType.EVIDENCE,
                ReasoningStepType.VERIFICATION,
                ReasoningStepType.CORRECTION,
            ]:
                key_findings.append(f"- {step.thought[:100]}")
        
        prompt = f"""Question: "{question}"

Key findings from analysis:
{chr(10).join(key_findings[:5])}

Synthesize these findings into a clear, concise answer.
Be specific and provide the most likely answer based on all evidence.
Rate final confidence [CONF: X.X]"""
        
        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        confidence = self._parse_confidence(text)
        thought = self._remove_confidence_tag(text)
        
        return self._create_step(
            ReasoningStepType.CONCLUSION,
            thought,
            confidence,
            depends_on=[s.step_id for s in steps[-3:]],
        )
    
    def _calculate_chain_confidence(self, steps: List[ReasoningStep]) -> float:
        """Calculate overall chain confidence"""
        if not steps:
            return 0.0
        
        # Weight by step type (conclusions matter more)
        weights = {
            ReasoningStepType.OBSERVATION: 0.5,
            ReasoningStepType.DECOMPOSITION: 0.3,
            ReasoningStepType.EVIDENCE: 0.8,
            ReasoningStepType.HYPOTHESIS: 0.7,
            ReasoningStepType.VERIFICATION: 0.9,
            ReasoningStepType.CORRECTION: 0.6,
            ReasoningStepType.CONCLUSION: 1.0,
            ReasoningStepType.INFERENCE: 0.8,
            ReasoningStepType.SYNTHESIS: 0.8,
        }
        
        weighted_sum = sum(
            s.confidence * weights.get(s.step_type, 0.5)
            for s in steps
        )
        weight_total = sum(weights.get(s.step_type, 0.5) for s in steps)
        
        # Penalize if corrections were needed
        correction_penalty = sum(1 for s in steps if s.is_corrected) * 0.05
        
        base_confidence = weighted_sum / weight_total if weight_total > 0 else 0
        return max(0.0, min(1.0, base_confidence - correction_penalty))
    
    def _parse_confidence(self, text: str) -> float:
        """Parse confidence score from text"""
        import re
        match = re.search(r'\[CONF:\s*(\d+\.?\d*)\]', text, re.IGNORECASE)
        if match:
            try:
                return float(match.group(1))
            except:
                pass
        
        # Fallback: estimate from text
        low_words = ['uncertain', 'unclear', 'maybe', 'possibly', 'might']
        high_words = ['definitely', 'clearly', 'certainly', 'obviously', 'confirmed']
        
        text_lower = text.lower()
        if any(w in text_lower for w in high_words):
            return 0.85
        elif any(w in text_lower for w in low_words):
            return 0.45
        else:
            return 0.65  # Default medium confidence
    
    def _remove_confidence_tag(self, text: str) -> str:
        """Remove confidence tag from text"""
        import re
        return re.sub(r'\[CONF:\s*\d+\.?\d*\]', '', text, flags=re.IGNORECASE).strip()
    
    def _extract_evidence(self, text: str) -> List[Evidence]:
        """Extract evidence items from text"""
        evidence = []
        
        # Look for bullet points or numbered items
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if line and (line.startswith('-') or line.startswith('•') or 
                        (len(line) > 2 and line[0].isdigit() and line[1] in '.)')):
                # Remove prefix
                if line[0] in '-•':
                    line = line[1:].strip()
                elif line[0].isdigit():
                    line = line.split('.', 1)[-1].strip() if '.' in line else line.split(')', 1)[-1].strip()
                
                if len(line) > 10:
                    evidence.append(Evidence(
                        evidence_type=EvidenceType.VISUAL,
                        description=line[:200],
                        confidence=0.7,
                    ))
        
        return evidence[:5]  # Max 5 evidence items
    
    def quick_reason(
        self,
        image: Image.Image,
        question: str,
    ) -> Tuple[str, float]:
        """
        Quick reasoning for simple questions.
        
        Returns:
            (answer, confidence)
        """
        chain = self.reason(image, question)
        return chain.final_answer, chain.final_confidence


# =============================================================================
# VISUAL HYPOTHESIS TESTER
# =============================================================================

class VisualHypothesisTester:
    """
    Test specific hypotheses against visual evidence.
    
    Example:
        tester = VisualHypothesisTester()
        
        result = tester.test(
            image,
            hypothesis="The user is logged in",
            check_for=["profile icon", "logout button", "username"]
        )
        
        print(f"Supported: {result['supported']}")
        print(f"Confidence: {result['confidence']}")
    """
    
    def __init__(self):
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def test(
        self,
        image: Image.Image,
        hypothesis: str,
        check_for: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Test a hypothesis against the image.
        
        Args:
            image: Visual evidence
            hypothesis: Statement to verify
            check_for: Specific elements to look for
            
        Returns:
            Dict with supported, confidence, evidence_for, evidence_against
        """
        vlm = self._get_vlm()
        
        check_text = ""
        if check_for:
            check_text = f"\n\nSpecifically look for: {', '.join(check_for)}"
        
        prompt = f"""Test this hypothesis: "{hypothesis}"
{check_text}

Analyze the image and determine if the hypothesis is true or false.
List evidence FOR and AGAINST the hypothesis.

Format:
VERDICT: [TRUE/FALSE/UNCERTAIN]
CONFIDENCE: [0.0-1.0]

EVIDENCE FOR:
- [evidence]

EVIDENCE AGAINST:
- [evidence]"""
        
        result = vlm.query(image, prompt)
        text = result.answer or result.text
        
        # Parse response
        verdict = "uncertain"
        if "VERDICT: TRUE" in text.upper():
            verdict = "supported"
        elif "VERDICT: FALSE" in text.upper():
            verdict = "rejected"
        
        # Parse confidence
        import re
        conf_match = re.search(r'CONFIDENCE:\s*(\d+\.?\d*)', text, re.IGNORECASE)
        confidence = float(conf_match.group(1)) if conf_match else 0.5
        
        # Parse evidence
        evidence_for = []
        evidence_against = []
        
        in_for = False
        in_against = False
        
        for line in text.split('\n'):
            line = line.strip()
            if 'EVIDENCE FOR' in line.upper():
                in_for = True
                in_against = False
            elif 'EVIDENCE AGAINST' in line.upper():
                in_for = False
                in_against = True
            elif line.startswith('-') and len(line) > 3:
                item = line[1:].strip()
                if in_for:
                    evidence_for.append(item)
                elif in_against:
                    evidence_against.append(item)
        
        return {
            "hypothesis": hypothesis,
            "verdict": verdict,
            "supported": verdict == "supported",
            "confidence": confidence,
            "evidence_for": evidence_for,
            "evidence_against": evidence_against,
        }
    
    def compare_hypotheses(
        self,
        image: Image.Image,
        hypotheses: List[str],
    ) -> List[Dict[str, Any]]:
        """
        Compare multiple hypotheses and rank by likelihood.
        """
        results = []
        for h in hypotheses:
            result = self.test(image, h)
            results.append(result)
        
        # Rank by confidence (supported hypotheses first)
        results.sort(
            key=lambda r: (r['supported'], r['confidence']),
            reverse=True
        )
        
        for i, r in enumerate(results):
            r['rank'] = i + 1
        
        return results


# =============================================================================
# UNCERTAINTY QUANTIFIER
# =============================================================================

class UncertaintyQuantifier:
    """
    Quantify uncertainty in visual observations.
    
    Example:
        quantifier = UncertaintyQuantifier()
        
        uncertainty = quantifier.quantify(image, question)
        print(f"Aleatoric: {uncertainty['aleatoric']}")  # Inherent image ambiguity
        print(f"Epistemic: {uncertainty['epistemic']}")  # Model uncertainty
    """
    
    def __init__(self, num_samples: int = 3):
        self.num_samples = num_samples
        self._vlm = None
    
    def _get_vlm(self):
        if self._vlm is None:
            from ..tools.implementations import get_model_manager
            self._vlm = get_model_manager().get_vlm()
        return self._vlm
    
    def quantify(
        self,
        image: Image.Image,
        question: str,
    ) -> Dict[str, Any]:
        """
        Quantify uncertainty for a visual question.
        
        Returns:
            Dict with uncertainty metrics
        """
        vlm = self._get_vlm()
        
        # Get multiple answers to measure consistency
        answers = []
        confidences = []
        
        for i in range(self.num_samples):
            prompt = f"""{question}
            
Give a direct answer, then rate your confidence [CONF: X.X].
Sample {i+1}/{self.num_samples}."""
            
            result = vlm.query(image, prompt)
            text = result.answer or result.text
            
            # Parse confidence
            import re
            match = re.search(r'\[CONF:\s*(\d+\.?\d*)\]', text, re.IGNORECASE)
            conf = float(match.group(1)) if match else 0.5
            
            # Clean answer
            answer = re.sub(r'\[CONF:\s*\d+\.?\d*\]', '', text).strip()
            
            answers.append(answer)
            confidences.append(conf)
        
        # Calculate uncertainty metrics
        avg_confidence = np.mean(confidences)
        confidence_std = np.std(confidences)
        
        # Measure answer consistency (rough approximation)
        # In practice, would use embedding similarity
        unique_answers = len(set(answers))
        consistency = 1.0 - (unique_answers - 1) / max(1, len(answers) - 1)
        
        # Aleatoric uncertainty: inherent ambiguity (low confidence across samples)
        aleatoric = 1.0 - avg_confidence
        
        # Epistemic uncertainty: model uncertainty (high variance in answers)
        epistemic = confidence_std + (1.0 - consistency) * 0.5
        
        # Total uncertainty
        total = (aleatoric + epistemic) / 2
        
        return {
            "question": question,
            "aleatoric_uncertainty": round(aleatoric, 3),
            "epistemic_uncertainty": round(epistemic, 3),
            "total_uncertainty": round(total, 3),
            "avg_confidence": round(avg_confidence, 3),
            "consistency": round(consistency, 3),
            "samples": self.num_samples,
            "sample_answers": answers,
        }


# =============================================================================
# REASONING TOOL DEFINITIONS
# =============================================================================

REASONING_TOOLS = [
    {
        "name": "reason_about_image",
        "description": "Perform multi-step chain-of-thought reasoning to answer complex visual questions with confidence scoring.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Complex question requiring reasoning"
                },
                "context": {
                    "type": "string",
                    "description": "Optional additional context"
                }
            },
            "required": ["question"]
        }
    },
    {
        "name": "test_hypothesis",
        "description": "Test a specific hypothesis against the current screen, gathering supporting and contradicting evidence.",
        "parameters": {
            "type": "object",
            "properties": {
                "hypothesis": {
                    "type": "string",
                    "description": "Statement to verify (e.g., 'The user is logged in')"
                },
                "look_for": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific elements to check for"
                }
            },
            "required": ["hypothesis"]
        }
    },
    {
        "name": "compare_hypotheses",
        "description": "Compare multiple hypotheses and rank them by likelihood based on visual evidence.",
        "parameters": {
            "type": "object",
            "properties": {
                "hypotheses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of hypotheses to compare"
                }
            },
            "required": ["hypotheses"]
        }
    },
    {
        "name": "quantify_uncertainty",
        "description": "Measure how uncertain the answer to a visual question is.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Question to quantify uncertainty for"
                }
            },
            "required": ["question"]
        }
    },
    {
        "name": "get_reasoning_confidence",
        "description": "Get a confidence score for how certain we are about a visual observation.",
        "parameters": {
            "type": "object",
            "properties": {
                "observation": {
                    "type": "string",
                    "description": "The observation to rate confidence for"
                }
            },
            "required": ["observation"]
        }
    },
    {
        "name": "decompose_visual_question",
        "description": "Break down a complex visual question into simpler sub-questions.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Complex question to decompose"
                }
            },
            "required": ["question"]
        }
    },
]


def get_reasoning_tool_definitions() -> List[Dict]:
    """Get reasoning tool definitions"""
    return REASONING_TOOLS


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

_reasoner: Optional[ChainOfThoughtReasoner] = None
_hypothesis_tester: Optional[VisualHypothesisTester] = None
_uncertainty_quantifier: Optional[UncertaintyQuantifier] = None


def get_reasoner() -> ChainOfThoughtReasoner:
    global _reasoner
    if _reasoner is None:
        _reasoner = ChainOfThoughtReasoner()
    return _reasoner


def get_hypothesis_tester() -> VisualHypothesisTester:
    global _hypothesis_tester
    if _hypothesis_tester is None:
        _hypothesis_tester = VisualHypothesisTester()
    return _hypothesis_tester


def get_uncertainty_quantifier() -> UncertaintyQuantifier:
    global _uncertainty_quantifier
    if _uncertainty_quantifier is None:
        _uncertainty_quantifier = UncertaintyQuantifier()
    return _uncertainty_quantifier


def reason(image: Image.Image, question: str) -> ReasoningChain:
    """Quick multi-step reasoning"""
    return get_reasoner().reason(image, question)


def test_hypothesis(image: Image.Image, hypothesis: str) -> Dict[str, Any]:
    """Quick hypothesis testing"""
    return get_hypothesis_tester().test(image, hypothesis)


def quantify_uncertainty(image: Image.Image, question: str) -> Dict[str, Any]:
    """Quick uncertainty quantification"""
    return get_uncertainty_quantifier().quantify(image, question)
