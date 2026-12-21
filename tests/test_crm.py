from agent_hub import crm


def test_find_customer_partial_and_case_insensitive():
    result = crm.find_customer("nordwind")
    assert result["found"] and result["name"] == "Nordwind Logistik"
    assert result["owner"] == "Anna"


def test_find_customer_missing():
    assert crm.find_customer("Acme Rockets") == {"found": False, "query": "Acme Rockets"}


def test_open_deals_only_open_stages_sorted_by_amount():
    deals = crm.list_open_deals()
    assert {d["stage"] for d in deals} <= {"discovery", "proposal"}
    amounts = [d["amount_eur"] for d in deals]
    assert amounts == sorted(amounts, reverse=True)
    assert all(d["customer"] != "Fjord Energy" for d in deals)  # its only deal is won


def test_open_deals_for_one_customer():
    deals = crm.list_open_deals("Nordwind")
    assert len(deals) == 2 and {d["customer"] for d in deals} == {"Nordwind Logistik"}


def test_create_follow_up_task():
    result = crm.create_follow_up_task("Helix", "Send proposal", due_in_days=2)
    assert result["created"] and result["customer"] == "Helix Retail"


def test_create_follow_up_task_unknown_customer():
    assert crm.create_follow_up_task("Nobody GmbH", "x")["created"] is False


def test_list_customers_and_tasks():
    assert len(crm.list_customers()) == 5
    crm.create_follow_up_task("Saga", "Call about portal", due_in_days=1)
    tasks = crm.list_tasks()
    assert tasks[0]["customer"] == "Saga Software"
