from evals.run_evals import load_cases, score


def test_dataset_is_well_formed():
    cases = load_cases()
    assert len(cases) >= 15
    assert len({c["id"] for c in cases}) == len(cases)


def test_score_flags_forbidden_tool():
    case = {
        "expect_tools": ["find_customer"],
        "forbid_tools": ["create_follow_up_task"],
        "expect_customers": ["Fjord Energy"],
    }
    good = score(case, ["find_customer"], ["Fjord Energy"])
    bad = score(case, ["find_customer", "create_follow_up_task"], ["Fjord Energy"])
    assert good == {"tools_ok": True, "customers_ok": True, "valid": True}
    assert bad["tools_ok"] is False
