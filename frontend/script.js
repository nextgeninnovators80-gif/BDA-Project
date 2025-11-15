async function predict() {

    // Build JSON exactly as backend expects
    const data = {
        AdrActCnt: Number(document.getElementById("AdrActCnt").value),
        CapMVRVCur: Number(document.getElementById("CapMVRVCur").value),
        CapMrktCurUSD: Number(document.getElementById("CapMrktCurUSD").value),
        HashRate: Number(document.getElementById("HashRate").value),
        NVTAdj: Number(document.getElementById("NVTAdj").value),
        SplyCur: Number(document.getElementById("SplyCur").value),
        TxCnt: Number(document.getElementById("TxCnt").value),
        TxTfrValAdjUSD: Number(document.getElementById("TxTfrValAdjUSD").value),
        VelCur1yr: Number(document.getElementById("VelCur1yr").value)
    };

    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (result.error) {
            document.getElementById("result").innerHTML =
                "<p class='error'>❌ " + result.error + "</p>";
        } 
        else {
            document.getElementById("result").innerHTML =
                "<p class='success'>Predicted ETH Price: $" +
                result.RandomForest_PriceUSD.toFixed(2) + "</p>";
        }

    } catch (error) {
        document.getElementById("result").innerHTML =
            "<p class='error'>❌ Could not connect to API server</p>";
    }
}