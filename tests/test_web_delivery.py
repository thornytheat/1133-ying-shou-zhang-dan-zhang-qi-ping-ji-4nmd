from invoicecover.delivery import MODULES, application


def test_real_overview_returns_operational_evidence():
    response = application.test_client().get("/api/overview")
    assert response.status_code == 200
    model = response.get_json()
    assert len(model["run_id"]) == 12
    assert 4 <= len(model["metrics"]) <= 6
    assert len(model["stages"]) == len(MODULES)
    assert len(model["rows"]) >= 6
    assert all(model["columns"] for row in model["rows"] if row)
    assert len(model["series"]) >= 5


def test_scenario_result_and_stage_use_same_snapshot():
    client = application.test_client()
    response = client.post("/api/scenario", json={"capacity": 3})
    assert response.status_code == 200
    result = response.get_json()
    stage = client.get(f"/api/stages/{MODULES[-1][0]}?capacity=3").get_json()
    assert stage == {**result["stages"][-1], "run_id": result["run_id"]}


def test_malformed_capacity_and_unknown_stages_are_explicit():
    client = application.test_client()
    for data in ({"capacity": True}, {"capacity": 0}, {"capacity": 101}, {}, [1]):
        response = client.post("/api/scenario", json=data)
        assert response.status_code == 400
        assert response.get_json()["code"] == "INVALID_SCENARIO"
    assert client.get("/api/stages/unknown").get_json()["code"] == "UNKNOWN_STAGE"


def test_health_page_and_local_assets():
    client = application.test_client()
    assert client.get("/health").get_json()["service"] == "invoicecover"
    body = client.get("/").get_data(as_text=True)
    assert "应收账单账期评级" in body and "theme.css" in body
    assert client.get("/static/workbench.js").status_code == 200


def test_repeated_scenario_has_the_same_run_fingerprint():
    client = application.test_client()
    first = client.post("/api/scenario", json={"capacity": 5}).get_json()
    second = client.post("/api/scenario", json={"capacity": 5}).get_json()
    assert first == second


def test_large_request_returns_structured_error():
    response = application.test_client().post(
        "/api/scenario", json={"capacity": "X" * 9000}
    )
    assert response.status_code == 413
    assert response.get_json()["code"] == "REQUEST_TOO_LARGE"


def test_revision_endpoint_returns_per_debtor_corrections():
    client = application.test_client()
    response = client.post("/api/revision", json={"batch_ref": "COR-2026-09-A"})
    assert response.status_code == 200
    payload = response.get_json()
    statuses = {row["经销商"]: row for row in payload["records"]}
    assert statuses["灵石代理"]["更正状态"] == "差异登记"
    # 已被引用的户原结论保持有效，重评结论仅登记
    assert statuses["灵石代理"]["当前有效处置"] == "保留原账期"
    assert statuses["灵石代理"]["重评处置"] == "待下班复核"
    assert statuses["海西配件"]["更正状态"] == "撤回重发"
    assert {row["编号"] for row in payload["deferred"]} == {"BX-15-1", "RC-21-1"}
    assert payload["评分卡"]


def test_revision_endpoint_is_idempotent_on_rerun():
    client = application.test_client()
    first = client.post("/api/revision", json={"batch_ref": "COR-2026-09-A"}).get_json()
    second = client.post("/api/revision", json={"batch_ref": "COR-2026-09-A"}).get_json()
    assert second["fingerprints"]["ledger_entries"] == first["fingerprints"]["ledger_entries"]
    assert second["records"] == first["records"]


def test_revision_endpoint_rejects_malformed_batch_ref():
    client = application.test_client()
    for body in ({}, {"batch_ref": 1}, {"batch_ref": ""}, {"batch_ref": "ok", "x": 1}):
        response = client.post("/api/revision", json=body)
        assert response.status_code == 400
        assert response.get_json()["code"] == "INVALID_REVISION"
