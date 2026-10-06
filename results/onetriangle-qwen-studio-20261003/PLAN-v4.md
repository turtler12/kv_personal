# Follow-up: independent values and factual-edit consistency

V3 passed the main 512-question task test but failed its predeclared changed-fact threshold: 110/128, 85.94% versus required90%. V3 results remain frozen and must retain that failure. V4 removes service-number/revision-number correlation and adds paired contexts with independently changed revisions. Training warm-starts V3 step320; model weights remain frozen. New dataset seed20261005, new development and sealed test. No V3 test case was selected for training.

Plan fixed before V4 outcomes: 256selected training documents plus64natural calibration records, fullsupervisedcontexts, 256updates at3e-6, teacherKL2.0, normalizedcacheMSE0.1 +naturalaux0.1, evaluateevery64 on16devdocuments. Select developmentexact+EOS thenNLL only. Keep acceptance thresholds inACCEPTANCE.md unchanged. Test128freshdocuments×4questions +128changedfact +128nocontext +integritycontrols; same512/2048/8192 nominalpadding latency/fanout.

Test SHA43a797c2d142ddf9ae8fa9d6bbe7f4dcdafedc2c859bb413b6f29a12eec89294. Dev SHA3771fc2c7887fb1e3c407e8b464831392178e16b849d8f854871b60dfef1d3dc. V3 andV4 accuracy values are different test distributions, not a paired improvement estimate.
