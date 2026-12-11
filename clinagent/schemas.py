from typing import Literal
from pydantic import BaseModel, Field

Status = Literal["met", "not_met", "missing"]
Decision = Literal["approve", "pend", "refer"]


class Plan(BaseModel):
    service: Literal["cpap", "home_oxygen", "mri_lumbar", "glp1_weight"]
    queries: list[str] = Field(description="2-4 search queries to find the policy criteria text")


class Fact(BaseModel):
    name: str = Field(description="e.g. AHI, SpO2, BMI, weeks_of_PT")
    value: str
    quote: str = Field(description="verbatim span from the clinical note")


class Facts(BaseModel):
    facts: list[Fact]


class Finding(BaseModel):
    criterion: str = Field(description="criterion key from the checklist")
    status: Status
    evidence: str = Field(description="quote from note supporting the status, or '' if missing")
    citation_ids: list[str] = Field(description="policy chunk ids supporting the rule applied")


class Review(BaseModel):
    findings: list[Finding]
    decision: Decision
    rationale: str


class Verdict(BaseModel):
    passed: bool
    issues: list[str] = Field(description="concrete problems the reviewer must fix; empty if passed")
