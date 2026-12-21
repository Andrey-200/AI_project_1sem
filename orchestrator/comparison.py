
def compare_results(dispatcher_result: dict, classification_result: dict) -> list:
    discrepancies = []

    dispatcher_type = dispatcher_result.get("document_type")
    classification_type = classification_result.get("document_type")

    if dispatcher_type != classification_type:
        discrepancies.append({"field": "document_type", "dispatcher": dispatcher_type, "classification_agent": classification_type})

    dispatcher_fields = dispatcher_result.get("fields", {})
    classification_fields = classification_result.get("fields", {})

    for field in dispatcher_fields.keys() & classification_fields.keys():
        dispatcher_value = dispatcher_fields[field]
        classification_value = classification_fields[field]

        if isinstance(dispatcher_value, str):
            dispatcher_value = " ".join(dispatcher_value.split())

        if isinstance(classification_value, str):
            classification_value = " ".join(classification_value.split())

        if dispatcher_value != classification_value:
            discrepancies.append({"field": field, "dispatcher": dispatcher_fields[field], "classification_agent": classification_fields[field]})

    return discrepancies
