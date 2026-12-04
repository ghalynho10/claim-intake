"""The friendly label of every claim field and the five groups the review page
shows them in (spec 0007, AC-10).

One table feeds the form's 422 messages and every page, so a label is never
spelled two ways. The groups follow contract order, which is also the order
"Next field to check" walks. This module imports no other `ui` module, so the
form parser and the page builders can both import it without a cycle.
"""

from claim_intake.fields import FieldName

FIELD_LABELS: dict[FieldName, str] = {
    FieldName.POLICY_NUMBER: "Policy number",
    FieldName.REPORTER_NAME: "Reporter name",
    FieldName.REPORTER_CONTACT: "Reporter contact",
    FieldName.REPORTER_RELATIONSHIP: "Relationship to policyholder",
    FieldName.LOSS_DATE: "Loss date",
    FieldName.LOSS_TIME: "Loss time",
    FieldName.LOSS_LOCATION: "Loss location",
    FieldName.LOSS_DESCRIPTION: "Loss description",
    FieldName.VEHICLE_YEAR: "Vehicle year",
    FieldName.VEHICLE_MAKE: "Vehicle make",
    FieldName.VEHICLE_MODEL: "Vehicle model",
    FieldName.DRIVER_NAME: "Driver name",
    FieldName.OTHER_PARTY_NAME: "Other party name",
    FieldName.OTHER_PARTY_VEHICLE: "Other party vehicle",
    FieldName.OTHER_PARTY_INSURER: "Other party insurer",
    FieldName.INJURIES_REPORTED: "Injuries reported",
    FieldName.INJURIES_WHO: "Who was injured",
    FieldName.POLICE_REPORT_FILED: "Police report filed",
    FieldName.POLICE_REPORT_NUMBER: "Police report number",
}

FIELD_GROUPS: tuple[tuple[str, tuple[FieldName, ...]], ...] = (
    (
        "Reporter and policy",
        (
            FieldName.POLICY_NUMBER,
            FieldName.REPORTER_NAME,
            FieldName.REPORTER_CONTACT,
            FieldName.REPORTER_RELATIONSHIP,
        ),
    ),
    (
        "Loss",
        (
            FieldName.LOSS_DATE,
            FieldName.LOSS_TIME,
            FieldName.LOSS_LOCATION,
            FieldName.LOSS_DESCRIPTION,
        ),
    ),
    (
        "Vehicle",
        (
            FieldName.VEHICLE_YEAR,
            FieldName.VEHICLE_MAKE,
            FieldName.VEHICLE_MODEL,
            FieldName.DRIVER_NAME,
        ),
    ),
    (
        "Other party",
        (
            FieldName.OTHER_PARTY_NAME,
            FieldName.OTHER_PARTY_VEHICLE,
            FieldName.OTHER_PARTY_INSURER,
        ),
    ),
    (
        "Injuries and police",
        (
            FieldName.INJURIES_REPORTED,
            FieldName.INJURIES_WHO,
            FieldName.POLICE_REPORT_FILED,
            FieldName.POLICE_REPORT_NUMBER,
        ),
    ),
)
