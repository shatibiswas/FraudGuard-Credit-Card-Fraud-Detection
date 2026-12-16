from src.alerts import init_db, create_alert, get_alerts, update_alert

def test_alert_lifecycle(tmp_path):
    db = tmp_path / "alerts.db"
    init_db(db)
    alert_id = create_alert(db, "TX-1", 0.91, "High", "Potential Fraud")
    update_alert(db, alert_id, "Under Review", "Check transaction")
    alerts = get_alerts(db)
    assert len(alerts) == 1
    assert alerts.iloc[0]["status"] == "Under Review"
    assert alerts.iloc[0]["analyst_note"] == "Check transaction"
