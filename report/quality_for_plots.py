"""Only fully observed scores and paired changes are plotted."""

def observed_quality(row, metric):
    """Draw a score only when its own full denominator was observed."""
    count={"f1":"questions_with_generation","nll_nats_per_token":"questions_with_nll"}[metric]
    if not row.get(metric) or not row.get(count) or int(row[count])!=int(row["questions"]):
        return float("nan")
    return float(row[metric])


def comparable_quality(row):
    return bool(row["baseline"] and row["delta_f1"] and row["delta_nll"]
                and row["complete_pairs"] and int(row["complete_pairs"])==int(row["questions"])>0)
