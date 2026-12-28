"""The API tab: turn it on, see the address, set the essentials and watch what is being sent."""
from PySide6.QtCore import QRegularExpression
from PySide6.QtGui import QGuiApplication, QRegularExpressionValidator
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget)

import api
from widgets import Choice, Note

KEEP = 100  # latest requests in the list


class ApiTab(QWidget):
    def __init__(self, cfg, server):
        super().__init__()
        self.cfg, self.api = cfg, server
        self.rows = {}  # request number -> list row
        box = QVBoxLayout(self)
        self.on = QCheckBox("Turn on the API")
        self.on.setChecked(cfg["api"])
        self.on.toggled.connect(lambda on: self._change("api", on))
        box.addWidget(self.on)
        hint = QLabel("Other programs can send audio here and get the text back. It works like the OpenAI transcription "
                      "API. Recordings and the queue go first, requests wait for them. The program must stay open.")
        hint.setWordWrap(True)
        box.addWidget(hint)

        form = QFormLayout()
        box.addLayout(form)
        self.address = QLineEdit()
        self.address.setReadOnly(True)
        self.copy = QPushButton("Copy")
        self.copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.address.text()))
        row = QHBoxLayout()
        row.addWidget(self.address, 1)
        row.addWidget(self.copy)
        form.addRow("Address", row)
        self.network = Choice()
        self.network.fill([("This computer only", False), ("Local network", True)], cfg["api_network"])
        self.network.currentIndexChanged.connect(lambda: self._change("api_network", self.network.currentData()))
        form.addRow("Available to", self.network)
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(cfg["api_port"])
        self.port.setKeyboardTracking(False)  # the number is still being typed
        self.port.valueChanged.connect(lambda port: self._change("api_port", port))
        form.addRow("Port", self.port)
        self.key = QLineEdit(cfg["api_key"])
        self.key.setPlaceholderText("Not required")
        self.key.setValidator(QRegularExpressionValidator(QRegularExpression("[!-~]*"), self))
        self.key.setToolTip("If set, other programs must send the same key.")
        self.key.textChanged.connect(lambda key: (cfg.put("api_key", key), self.refresh()))
        form.addRow("API key", self.key)

        self.note = Note()
        box.addWidget(self.note)
        self.warning = Note("warn")
        box.addWidget(self.warning)
        self.list = QTreeWidget()
        self.list.setHeaderLabels(["Request", "Status"])
        self.list.setRootIsDecorated(False)
        self.list.header().setStretchLastSection(False)
        self.list.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.list.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        box.addWidget(self.list, 1)
        self.api.told.connect(self.show_request)
        self.api.listen()
        self.refresh()

    def showEvent(self, event):
        self.refresh()  # the computer may have joined another network meanwhile
        super().showEvent(event)

    def _change(self, key, value):
        self.cfg.put(key, value)
        self.api.listen()
        self.refresh()

    def refresh(self):
        on, network, key = self.cfg["api"], self.cfg["api_network"], self.cfg["api_key"]
        hosts = api.addresses() if network else ["127.0.0.1"]
        urls = [f"http://{host}:{self.cfg['api_port']}/v1" for host in hosts]
        self.address.setText(urls[0] if urls else "")
        for widget in (self.address, self.copy):
            widget.setEnabled(on and bool(urls) and not self.api.problem)
        note, warning = "", self.api.problem
        if on and network and not warning:
            note = "If Windows asks about network access, allow it."
            if len(urls) > 1:
                note += " If this address does not open, try: " + ", ".join(hosts[1:])
            warning = "This computer is not connected to a network." if not urls else \
                "" if key else "Anyone on your network can use it. To prevent that, set an API key."
        self.note.setText(note)
        self.warning.setText(warning)

    def show_request(self, number, name, status, hint):
        row = self.rows.get(number)
        if not row:
            row = self.rows[number] = QTreeWidgetItem([name])
            self.list.insertTopLevelItem(0, row)
            if old := self.list.takeTopLevelItem(KEEP):
                self.rows = {n: r for n, r in self.rows.items() if r is not old}
        row.setText(1, status)
        row.setToolTip(0, name)
        row.setToolTip(1, hint)
