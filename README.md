
"We are building an integrated maintenance-reasoning system that connects failure prediction, the aircraft system graph, regulatory knowledge, and constrained scheduling — so that every maintenance decision is predictive, compliant, optimal, and explainable. No existing system closes that loop.
Aviation maintenance decision-making is fragmented across four disconnected worlds — failure prediction, aircraft system knowledge, regulatory compliance, and scheduling — and no integrated system reasons across all four to produce safe, compliant, optimal, and explainable maintenance decisions.
Why this problem is real and expensive
An AOG (Aircraft on Ground) event can cost an airline $10,000–$150,000 per day in lost revenue, plus passenger disruption and rebooking.

Unscheduled maintenance accounts for a large share of maintenance cost and delays — it is the expensive kind.

Airworthiness Directives (ADs) carry hard legal deadlines. Missing one grounds the aircraft and creates regulatory exposure.

Engineers spend significant time searching manuals and directives instead of diagnosing.
Maintenance planners solve a combinatorial scheduling problem by hand or with crude heuristics, producing suboptimal plans, unnecessary groundings, and idle hangar slots.
The sub-problems you actually resolve
Each sub-problem is a real failure mode of current practice, and each maps to a pillar. This is the important part: the architecture is problem-driven, not technology-driven.

Problem 1 — Failure is detected too late (reactive, not predictive)
Current practice: fixed-interval maintenance or reaction to a fault. Sensor data is collected but not converted into remaining-useful-life (RUL) estimates with confidence intervals.
Result: unscheduled failures, AOG events, emergency procurement.
Resolved by: Pillar 1 — ML/DL RUL prediction (C-MAPSS benchmark)
,
anomaly detection, degradation forecasting.
Measurable: RMSE and PHM score vs published baselines; predicted-vs-actual failure lead time.
Problem 2 — Faults are treated in isolation (no system reasoning)
A fault code is read alone. But aircraft systems are deeply interdependent — bleed air affects pressurization and engine start; hydraulics affect flight controls; electrical buses cascade. No one reasons about the blast radius of a degraded component.
Result: missed secondary risks, wrong prioritization, surprising cascading failures.
Resolved by: Pillar 3 — Neo4j ATA hierarchy, DEPENDS_ON / AFFECTS / GROUNDS relationships, failure-propagation queries.
Measurable: correctly identified downstream affected systems vs engineer ground truth.
Problem 3 — Knowledge is fragmented and unsearchable (manual archaeology)
AMM, IPC, AD, SB, MEL, fault-isolation manuals live in PDFs and separate systems. Engineers search manually. Answers are slow and inconsistently grounded.
Result: time wasted, inconsistent decisions, compliance risk.
Resolved by: Pillar 2 — RAG over manuals and directives with cited answers; LangGraph DiagnosisAgent + ComplianceAgent.
Measurable: retrieval accuracy, citation correctness, answer grounding rate (no hallucinated directives).
Problem 4 — Compliance is manual and error-prone (legal risk)
ADs have hard deadlines. SB applicability depends on serial number and configuration. MEL defines what can be deferred and for how long. Checking this manually is slow and fallible.
Result: missed deadlines, legal exposure, grounded aircraft.
Resolved by: Pillar 2 — ComplianceAgent that checks the plan against retrieved AD/SB/MEL text and the aircraft's configuration in Neo4j; CriticAgent that rejects non-compliant plans.
Measurable: compliance-check recall on a labeled test set; zero missed AD deadlines in simulation.
Problem 5 — Scheduling ignores the real constraint web (suboptimal plans)
Maintenance scheduling must simultaneously satisfy: MEL deadlines, hangar capacity, technician skills, spare-parts availability, aircraft availability for the flight schedule, and cost. Humans solve this with heuristics.
Result: unnecessary groundings, idle slots, parts shortages, delayed tasks.
Resolved by: Pillar 4 — OR-Tools CP-SAT constrained optimization, benchmarked against a rule-based planner.
Measurable: cost, groundings, and MEL-deadline violations vs baseline heuristic.
Problem 6 — Plans break under uncertainty (static schedules)
Failure predictions are probabilistic. Parts delivery is uncertain. AOG events are unpredictable. A schedule computed once becomes invalid.
Result: constant replanning by hand, firefighting.
Resolved by: Pillar 4 — RL adaptive rescheduling under disruption, benchmarked against the optimizer's static plan.
Measurable: recovery cost and downtime under simulated disruptions vs the static baseline.
Problem 7 — AI decisions are untrusted (black-box problem)
In aviation, every decision must be explainable and auditable. A black-box prediction will not be trusted or certified.
Result: AI stays in pilots/POCs, never reaches operations.
Resolved by: LangGraph CriticAgent producing a reasoned, cited, auditable explanation chain: prediction → graph evidence → regulatory citation → optimized slot → compliance verdict.
Measurable: every recommendation carries traceable evidence; human evaluation of explanation quality.
Problem 8 — Data lives in silos (no unified view)
Sensor streams, maintenance logs, parts inventory, flight schedule, and manuals are in different systems. No single view connects aircraft state to knowledge to plan.
Result: integration is the hidden cost of every maintenance AI project.
Resolved by: Pillar 4 — FastAPI services, PostgreSQL, Redis, event streaming (built last, after the reasoning core works).
The precise problem statement (for your proposal)
Given an aircraft with sensor streams, fault codes, a known system topology, a configuration (serial numbers, installed parts), and a body of regulations (AD/SB/MEL/AMM), and given a fleet with limited hangar slots, technicians, and spare parts, the problem is to produce a maintenance decision — what is failing, how urgent, what the manual requires, whether it is legally compliant, and when and where to schedule it — that is predictive, system-aware, regulation-grounded, cost-optimal, robust to uncertainty, and explainable to a human engineer."
