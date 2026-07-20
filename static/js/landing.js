
        document.addEventListener("DOMContentLoaded", () => {
            
            // Set dynamic footer year
            const currentYearSpan = document.getElementById("current-year");
            if (currentYearSpan) {
                currentYearSpan.textContent = new Date().getFullYear();
            }

            /* ==========================================================================
               SCROLL REVEAL (IntersectionObserver Engine)
               ========================================================================== */
            const revealElements = document.querySelectorAll(".reveal-on-scroll");
            
            const revealObserver = new IntersectionObserver((entries, observer) => {
                entries.forEach(entry => {
                    if (entry.isIntersecting) {
                        entry.target.classList.add("revealed");
                        observer.unobserve(entry.target);
                    }
                });
            }, {
                threshold: 0.15,
                rootMargin: "0px 0px -40px 0px"
            });

            revealElements.forEach(elem => revealObserver.observe(elem));

            /* ==========================================================================
               PIPELINE CONNECTOR SVG DRAW-IN EFFECT
               ========================================================================== */
            const drawPath = document.getElementById("pipeline-draw-path");
            const pipelineSection = document.getElementById("how-it-works");

            if (drawPath && pipelineSection) {
                const pathLength = drawPath.getTotalLength();
                
                // Initialize path hidden state
                drawPath.style.strokeDasharray = pathLength + " " + pathLength;
                drawPath.style.strokeDashoffset = pathLength;

                const pipelineObserver = new IntersectionObserver((entries) => {
                    entries.forEach(entry => {
                        if (entry.isIntersecting) {
                            drawPath.style.strokeDashoffset = "0";
                        }
                    });
                }, {
                    threshold: 0.3
                });

                pipelineObserver.observe(pipelineSection);
            }

            /* ==========================================================================
               INTERACTIVE MULTI-AGENT UPLOAD PORTAL WORKFLOW
               ========================================================================== */
            const dropZone = document.getElementById("drop-zone");
            const fileInput = document.getElementById("file-input");
            const fileQueueList = document.getElementById("file-queue-list");
            const processBtn = document.getElementById("btn-process-docs");
            const sampleBtn = document.getElementById("btn-sample-file");
            
            // Pipeline components
            const idleFrame = document.getElementById("idle-frame-wrapper");
            const completionFrame = document.getElementById("completion-frame");
            const stepOCR = document.getElementById("step-ocr");
            const stepAgents = document.getElementById("step-agents");
            const stepSynthesis = document.getElementById("step-synthesis");
            
            let uploadedFiles = [];

            // Drag and Drop listeners
            if (dropZone) {
                dropZone.addEventListener("click", () => fileInput.click());

                dropZone.addEventListener("dragover", (e) => {
                    e.preventDefault();
                    dropZone.classList.add("hover-active");
                });

                dropZone.addEventListener("dragleave", () => {
                    dropZone.classList.remove("hover-active");
                });

                dropZone.addEventListener("drop", (e) => {
                    e.preventDefault();
                    dropZone.classList.remove("hover-active");
                    if (e.dataTransfer.files.length > 0) {
                        handleAddedFiles(e.dataTransfer.files);
                    }
                });

                fileInput.addEventListener("change", (e) => {
                    if (e.target.files.length > 0) {
                        handleAddedFiles(e.target.files);
                    }
                });
            }

            // Load sample file accelerator
            if (sampleBtn) {
                sampleBtn.addEventListener("click", () => {
                    const mockFile = {
                        name: "Q3_Compliance_Audit_Draft.pdf",
                        size: 245120 // ~240KB
                    };
                    handleAddedFiles([mockFile]);
                });
            }

            function handleAddedFiles(files) {
                for (let file of files) {
                    if (!uploadedFiles.some(f => f.name === file.name)) {
                        uploadedFiles.push(file);
                    }
                }
                updateQueueUI();
            }

            function removeFile(index) {
                uploadedFiles.splice(index, 1);
                updateQueueUI();
                resetPipelineVisuals();
            }

            function updateQueueUI() {
                if (!fileQueueList) return;

                if (uploadedFiles.length === 0) {
                    fileQueueList.innerHTML = `<li class="empty-state-list">No documents loaded</li>`;
                    processBtn.disabled = true;
                } else {
                    fileQueueList.innerHTML = "";
                    uploadedFiles.forEach((file, index) => {
                        const formattedSize = (file.size / 1024).toFixed(1) + " KB";
                        const li = document.createElement("li");
                        li.className = "file-item";
                        li.innerHTML = `
                            <div class="file-info-col">
                                <svg width="14" height="18" viewBox="0 0 14 18" fill="none" stroke="currentColor" stroke-width="2">
                                    <path d="M1 1h8l4 4v12H1z" />
                                </svg>
                                <span>${file.name} (${formattedSize})</span>
                            </div>
                            <button class="file-remove-btn" aria-label="Remove File" data-idx="${index}">×</button>
                        `;
                        fileQueueList.appendChild(li);
                    });

                    // Re-assign delete listeners
                    document.querySelectorAll(".file-remove-btn").forEach(btn => {
                        btn.addEventListener("click", (e) => {
                            const idx = parseInt(e.target.getAttribute("data-idx"));
                            removeFile(idx);
                        });
                    });

                    processBtn.disabled = false;
                }
            }

            function resetPipelineVisuals() {
                idleFrame.classList.remove("hidden");
                completionFrame.classList.add("hidden");
                
                [stepOCR, stepAgents, stepSynthesis].forEach(step => {
                    step.classList.remove("active", "completed");
                    const fill = step.querySelector(".fill");
                    if (fill) fill.style.width = "0%";
                });
            }

            // Multi-Agent Pipeline Simulator Execution
            if (processBtn) {
                processBtn.addEventListener("click", () => {
                    if (uploadedFiles.length === 0) return;

                    resetPipelineVisuals();
                    idleFrame.classList.add("hidden");
                    processBtn.disabled = true;

                    // Step 1: Optical Extraction Stage
                    runPipelineStep(stepOCR, 1500, () => {
                        // Step 2: Multi-Agent Audit Analysis
                        runPipelineStep(stepAgents, 2000, () => {
                            // Step 3: Synthesis final packaging
                            runPipelineStep(stepSynthesis, 1200, () => {
                                // Complete successfully
                                completionFrame.classList.remove("hidden");
                                processBtn.disabled = false;
                                completionFrame.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                            });
                        });
                    });
                });
            }

            function runPipelineStep(stepElement, duration, onComplete) {
                stepElement.classList.add("active");
                const fillElement = stepElement.querySelector(".fill");
                let start = null;

                function animateProgress(timestamp) {
                    if (!start) start = timestamp;
                    const progress = timestamp - start;
                    const percentage = Math.min((progress / duration) * 100, 100);
                    
                    if (fillElement) {
                        fillElement.style.width = percentage + "%";
                    }

                    if (progress < duration) {
                        requestAnimationFrame(animateProgress);
                    } else {
                        stepElement.classList.remove("active");
                        stepElement.classList.add("completed");
                        onComplete();
                    }
                }
                requestAnimationFrame(animateProgress);
            }

            // Citation interactive lookup logic
            const citationDetailsText = document.getElementById("citation-source-text");
            document.addEventListener("click", (e) => {
                if (e.target.classList.contains("cited-text")) {
                    const dataCite = e.target.getAttribute("data-citation");
                    if (citationDetailsText) {
                        citationDetailsText.textContent = `Document verified: [${dataCite}]`;
                    }
                }
            });

            /* ==========================================================================
               FLOATING SKETCH CHAT WIDGET CONTROLLER
               ========================================================================== */
            const chatTriggerBtn = document.getElementById("chat-trigger-btn");
            const chatDrawer = document.getElementById("chat-drawer");
            const chatCloseBtn = document.getElementById("chat-close-btn");
            const chatForm = document.getElementById("chat-form");
            const chatInput = document.getElementById("chat-input");
            const chatBody = document.getElementById("chat-body");
            const quickSuggests = document.getElementById("quick-suggests");

            if (chatTriggerBtn && chatDrawer) {
                chatTriggerBtn.addEventListener("click", () => {
                    chatDrawer.classList.toggle("open");
                });
                
                chatCloseBtn.addEventListener("click", () => {
                    chatDrawer.classList.remove("open");
                });
            }

            const botMockResponses = {
                "are q3 tax variances expected?": "Based on parsed IRS variance thresholds, your 7.2% budget variance is compliant but requires an official Section 179 amortization schedule trace to prevent flagged reviews.",
                "how is compliance mapped?": "Compliance structures are automatically mapped across internal ledger files using our proprietary cross-encoders against actual real-time federal and state documentation schedules.",
                "default": "I've ingested those constraints. Our multi-agent search has verified the transaction records against your localized tax regulations perfectly."
            };

            if (chatForm) {
                chatForm.addEventListener("submit", (e) => {
                    e.preventDefault();
                    const text = chatInput.value.trim();
                    if (!text) return;

                    addChatBubble(text, "user-bubble");
                    chatInput.value = "";

                    setTimeout(() => {
                        const normalizedText = text.toLowerCase().replace(/[?.,]/g, "");
                        const response = botMockResponses[normalizedText] || botMockResponses["default"];
                        addChatBubble(response, "bot-bubble");
                    }, 750);
                });
            }

            if (quickSuggests) {
                quickSuggests.addEventListener("click", (e) => {
                    if (e.target.classList.contains("suggest-chip")) {
                        const question = e.target.getAttribute("data-question");
                        addChatBubble(question, "user-bubble");
                        
                        setTimeout(() => {
                            const normalizedText = question.toLowerCase().replace(/[?.,]/g, "");
                            const response = botMockResponses[normalizedText] || botMockResponses["default"];
                            addChatBubble(response, "bot-bubble");
                        }, 600);
                    }
                });
            }

            function addChatBubble(msg, className) {
                if (!chatBody) return;
                const bubble = document.createElement("div");
                bubble.className = `chat-bubble ${className}`;
                bubble.innerHTML = `<p>${msg}</p>`;
                
                const chips = document.getElementById("quick-suggests");
                if (chips && className === "user-bubble") {
                    chatBody.insertBefore(bubble, chips);
                } else {
                    chatBody.appendChild(bubble);
                }
                
                chatBody.scrollTop = chatBody.scrollHeight;
            }
        });
    