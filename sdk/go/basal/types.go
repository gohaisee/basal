package basal

// DecisionMode represents the honest intervention verdict from basal.
type DecisionMode string

const (
	ModePass  DecisionMode = "pass"
	ModeSteer DecisionMode = "steer"
	ModeVeto  DecisionMode = "veto"
)

// SteerReason explains why basal intervened.
type SteerReason string

const (
	ReasonNone                 SteerReason = "none"
	ReasonPrecedentVeto        SteerReason = "precedent_veto"
	ReasonStatisticalAdvantage SteerReason = "statistical_advantage"
)

// Context describes the state for a decision using text, dense vectors, and/or numeric scalars.
type Context struct {
	Text     string             `json:"text,omitempty"`
	StateVec []float32          `json:"state_vec,omitempty"`
	Scalars  map[string]float32 `json:"scalars,omitempty"`
}

// Candidate represents one action option evaluated by basal.
type Candidate struct {
	ActionID  string    `json:"action_id"`
	ActionVec []float32 `json:"action_vec,omitempty"`
}

// DecideRequest is sent to /v1/decide or basal_decide_json.
type DecideRequest struct {
	EntityID    string      `json:"entity_id"`
	Context     Context     `json:"context"`
	Candidates  []Candidate `json:"candidates"`
	ProposedIdx *int        `json:"proposed_idx,omitempty"`
	EpisodeID   string      `json:"episode_id,omitempty"`
}

// CandidateEval contains per-candidate Q, uncertainty, confidence bounds, and veto status.
type CandidateEval struct {
	ActionID string  `json:"action_id"`
	QHat     float32 `json:"q_hat"`
	Sigma    float32 `json:"sigma"`
	LCB      float32 `json:"lcb"`
	UCB      float32 `json:"ucb"`
	IsVetoed bool    `json:"is_vetoed"`
}

// Decision is returned by Decide.
type Decision struct {
	TraceID              uint64          `json:"trace_id"`
	Mode                 DecisionMode    `json:"mode"`
	Reason               SteerReason     `json:"reason"`
	RecommendedIdx       int             `json:"recommended_idx"`
	ExecutedIdx          int             `json:"executed_idx"`
	ProposedIdx          int             `json:"proposed_idx"`
	ExecutedActionID     string          `json:"executed_action_id"`
	RecommendedActionID  string          `json:"recommended_action_id"`
	Propensity           float32         `json:"propensity"`
	Explored             bool            `json:"explored"`
	SigmaDiff            float32         `json:"sigma_diff"`
	EntityContextVersion uint32          `json:"entity_context_version"`
	Candidates           []CandidateEval `json:"candidates"`
}

// OutcomeRequest records an observed reward for a previous trace_id.
type OutcomeRequest struct {
	TraceID      uint64  `json:"trace_id"`
	Reward       float32 `json:"reward"`
	Terminal     *bool   `json:"terminal,omitempty"`
	Catastrophic bool    `json:"catastrophic,omitempty"`
	ErrorSig     uint32  `json:"error_sig,omitempty"`
}

// OpeReport is the honest SN-Switch-DR off-policy evaluation audit report.
type OpeReport struct {
	Status              string  `json:"status"`
	NLogged             int     `json:"n_logged"`
	NValidPropensity    int     `json:"n_valid_propensity"`
	EffectiveSampleSize float32 `json:"effective_sample_size"`
	BaselineEstimate    float32 `json:"baseline_estimate"`
	BasalDREstimate     float32 `json:"basal_dr_estimate"`
	EstimatedLift       float32 `json:"estimated_lift"`
	CI95Low             float32 `json:"ci95_low"`
	CI95High            float32 `json:"ci95_high"`
	SteerRate           float32 `json:"steer_rate"`
	FalseSteerEstimate  float32 `json:"false_steer_estimate"`
}

// Stats contains runtime diagnostics for a basal engine instance.
type Stats struct {
	DModel               int    `json:"d_model"`
	RankR                int    `json:"rank_r"`
	HotEntities          int    `json:"hot_entities"`
	LoadedShards         int    `json:"loaded_shards"`
	PendingTraces        int    `json:"pending_traces"`
	EvictedPendingTraces uint64 `json:"evicted_pending_traces"`
	OpeSamples           int    `json:"ope_samples"`
	GlobalUpdates        uint64 `json:"global_updates"`
	TotalDecisions       uint64 `json:"total_decisions"`
	TotalOutcomes        uint64 `json:"total_outcomes"`
	EntityFootprintBytes int    `json:"entity_footprint_bytes"`
}

// BoolPtr returns a pointer to b for optional boolean request fields.
func BoolPtr(b bool) *bool { return &b }

// IntPtr returns a pointer to v for optional integer request fields.
func IntPtr(v int) *int { return &v }
