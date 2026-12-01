"""Decision-time contract: observations are not actuator setpoints."""
class InputAvailabilityError(ValueError):
    pass


def require_decision_proxy(proxy):
    # This checkpoint has no causal mask and requires all 40 measured inputs.
    # No boolean override or fabricated imputation can make it decision-ready.
    raise InputAvailabilityError(
        'Current HGT-HMEA checkpoint is historical-only: dynamic HGT requires '
        'future actual inputs including 5_25/5_26/5_27. Decision-time inference '
        'is blocked. Provide a separately trained/validated causal-input model '
        'and documented actuator setpoint mapping; historical diagnostics must '
        'explicitly opt in with --historical-diagnostic.')


def field_audit(schema):
    rows = []
    for c in schema.raw_cols:
        rows.append(dict(field=c, name=c, stage=0, role='raw_material_measurement',
            availability='requires_pre_episode_measurement_timestamp', action=False,
            decision_allowed=False, reason='No timestamps or initial measurement certificate in CSV'))
    for k, cols in enumerate(schema.process):
        for c in cols:
            if c in ('5_25', '5_26', '5_27'):
                role, when = 'post_action_outcome_measurement', 'after_stage_5_action'
                reason = 'Must remove from decision input; may only be predicted intermediate outputs'
            elif c in ('5_23', '5_24'):
                role, when = 'stage_inlet_measurement', 'potentially_before_stage_5_only'
                reason = 'Not known at episode start; timestamp required before stage 5, predict beforehand'
            elif k == 0:
                role, when = 'candidate_setpoint', 'requires_explicit_pre_action_plan'
                reason = 'Historical realized setting is not evidence of a pre-existing plan'
            else:
                role, when = 'actual_sensor_or_actuator_response', 'during_or_after_own_stage'
                reason = 'Actual frequency/temperature/flow is not a verified command; setpoint mapping missing'
            rows.append(dict(field=c, name=schema.names[c], stage=k + 1, role=role,
                availability=when, action=c in schema.actions[k], decision_allowed=False, reason=reason))
    for k, cols in enumerate(schema.outputs):
        for c in cols:
            rows.append(dict(field=c, name=schema.quality_names[c], stage=k + 1,
                role='quality_label', availability='after_stage_and_assay', action=False,
                decision_allowed=False, reason='Training target/offline evaluation only; runtime uses predictions'))
    return rows
