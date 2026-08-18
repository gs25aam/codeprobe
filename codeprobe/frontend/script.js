// ============================================================
// CODEPROBE - AI CODE GENERATOR
// FRONTEND → FASTAPI → DEEPSEEK-CODER + QLORA
// ============================================================


// ============================================================
// BACKEND CONFIGURATION
// ============================================================

const API_URL = "http://127.0.0.1:8000";


// ============================================================
// GET HTML ELEMENTS
// ============================================================

const questionInput = document.getElementById("question");
const languageSelect = document.getElementById("language");

const generateButton = document.getElementById("generateBtn");

const codeOutput = document.getElementById("codeOutput");
const outputStatus = document.getElementById("outputStatus");

const copyButton = document.getElementById("copyBtn");
const downloadButton = document.getElementById("downloadBtn");

const loader = document.getElementById("loader");
const buttonText = document.getElementById("buttonText");


// ============================================================
// STORE GENERATED CODE
// ============================================================

let generatedCode = "";


// ============================================================
// GENERATE CODE
// ============================================================

async function generateCode() {

    const question = questionInput.value.trim();
    const language = languageSelect.value;

    // --------------------------------------------------------
    // CHECK EMPTY QUESTION
    // --------------------------------------------------------

    if (!question) {

        alert("Please enter a coding question.");

        questionInput.focus();

        return;
    }


    // --------------------------------------------------------
    // SHOW LOADING STATE
    // --------------------------------------------------------

    generateButton.disabled = true;

    loader.classList.remove("hidden");

    buttonText.textContent = "Generating...";

    outputStatus.textContent = "AI is generating your code...";

    codeOutput.textContent = "Generating code...\n\nPlease wait.";


    // Disable output buttons while generating

    copyButton.disabled = true;

    downloadButton.disabled = true;


    try {

        // ----------------------------------------------------
        // SEND REQUEST TO FASTAPI
        // ----------------------------------------------------

        const response = await fetch(`${API_URL}/generate`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                question: question,

                language: language

            })

        });


        // ----------------------------------------------------
        // CHECK SERVER RESPONSE
        // ----------------------------------------------------

        if (!response.ok) {

            let errorMessage = "Code generation failed.";

            try {

                const errorData = await response.json();

                if (errorData.detail) {

                    errorMessage = errorData.detail;

                }

            } catch (error) {

                // Ignore JSON parsing error

            }

            throw new Error(errorMessage);
        }


        // ----------------------------------------------------
        // READ RESPONSE
        // ----------------------------------------------------

        const data = await response.json();


        // ----------------------------------------------------
        // STORE GENERATED CODE
        // ----------------------------------------------------

        generatedCode = data.code || "";


        // ----------------------------------------------------
        // DISPLAY GENERATED CODE
        // ----------------------------------------------------

        if (generatedCode.trim()) {

            codeOutput.textContent = generatedCode;

            outputStatus.textContent =
                `${language} code generated successfully`;

        } else {

            codeOutput.textContent =
                "The model did not return any code.";

            outputStatus.textContent =
                "No code generated.";

        }


        // ----------------------------------------------------
        // ENABLE ACTION BUTTONS
        // ----------------------------------------------------

        if (generatedCode.trim()) {

            copyButton.disabled = false;

            downloadButton.disabled = false;

        }


    } catch (error) {

        console.error("Generation error:", error);


        // ----------------------------------------------------
        // DISPLAY ERROR
        // ----------------------------------------------------

        codeOutput.textContent =
            "Unable to generate code.\n\n" +
            error.message;


        outputStatus.textContent =
            "Generation failed";


        // ----------------------------------------------------
        // COMMON BACKEND ERROR
        // ----------------------------------------------------

        if (
            error.message.includes("Failed to fetch")
        ) {

            codeOutput.textContent =
                "Unable to connect to the AI backend.\n\n" +
                "Make sure the FastAPI server is running:\n\n" +
                "http://127.0.0.1:8000";

        }

    } finally {

        // ----------------------------------------------------
        // RESTORE BUTTON
        // ----------------------------------------------------

        generateButton.disabled = false;

        loader.classList.add("hidden");

        buttonText.textContent = "Generate Code";

    }

}


// ============================================================
// COPY GENERATED CODE
// ============================================================

async function copyCode() {

    if (!generatedCode.trim()) {

        return;
    }


    try {

        await navigator.clipboard.writeText(
            generatedCode
        );


        const originalText =
            copyButton.textContent;


        copyButton.textContent =
            "Copied!";


        setTimeout(() => {

            copyButton.textContent =
                originalText;

        }, 1500);


    } catch (error) {

        console.error(
            "Copy failed:",
            error
        );

        alert(
            "Unable to copy the code."
        );

    }

}


// ============================================================
// DOWNLOAD GENERATED CODE
// ============================================================

function downloadCode() {

    if (!generatedCode.trim()) {

        return;
    }


    const language =
        languageSelect.value.toLowerCase();


    let extension = ".txt";


    if (language === "python") {

        extension = ".py";

    } else if (
        language === "c++" ||
        language === "cpp"
    ) {

        extension = ".cpp";

    }


    const blob = new Blob(
        [generatedCode],
        {
            type: "text/plain"
        }
    );


    const url =
        URL.createObjectURL(blob);


    const link =
        document.createElement("a");


    link.href = url;


    link.download =
        `generated_code${extension}`;


    document.body.appendChild(link);


    link.click();


    document.body.removeChild(link);


    URL.revokeObjectURL(url);

}


// ============================================================
// BUTTON EVENTS
// ============================================================

generateButton.addEventListener(
    "click",
    generateCode
);


copyButton.addEventListener(
    "click",
    copyCode
);


downloadButton.addEventListener(
    "click",
    downloadCode
);


// ============================================================
// KEYBOARD SHORTCUT
// Ctrl + Enter → Generate Code
// ============================================================

questionInput.addEventListener(
    "keydown",
    function (event) {

        if (
            event.ctrlKey &&
            event.key === "Enter"
        ) {

            event.preventDefault();

            generateCode();

        }

    }
);


// ============================================================
// INITIAL STATE
// ============================================================

copyButton.disabled = true;

downloadButton.disabled = true;

outputStatus.textContent =
    "Ready to generate code";

codeOutput.textContent =
    "// Your generated code will appear here.";


// ============================================================
// BACKEND CONNECTION CHECK
// ============================================================

async function checkBackend() {

    try {

        const response =
            await fetch(`${API_URL}/`);

        if (response.ok) {

            console.log(
                "CodeProbe backend connected successfully."
            );

        }

    } catch (error) {

        console.warn(
            "CodeProbe backend is not currently running."
        );

    }

}


checkBackend();