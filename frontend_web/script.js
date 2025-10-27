document.addEventListener('DOMContentLoaded', function () {
    // 确保 DOM 元素已加载完毕后再添加事件监听器
    const loginForm = document.getElementById("loginForm");
    if (loginForm) {
        loginForm.addEventListener("submit", function(event) {
            event.preventDefault();
            // 登录逻辑
        });
    }
});

// Login form handling
document.getElementById('loginForm').addEventListener('submit', function(event) {
    event.preventDefault();
    const username = document.getElementById('username').value;
    const password = document.getElementById('password').value;

    // Here you would typically validate against your backend
    // For now, let's just redirect to monitor page
    if (username && password) {
        window.location.href = 'monitor.html';
    } else {
        alert('请输入用户名和密码');
    }
});

// 注册功能
document.getElementById("registerForm").addEventListener("submit", function(event) {
    event.preventDefault();
    
    let username = document.getElementById("newUsername").value;
    let password = document.getElementById("newPassword").value;
    let confirmPassword = document.getElementById("confirmPassword").value;

    if (password === confirmPassword) {
        fetch('users.json')
            .then(response => response.json())
            .then(users => {
                const existingUser = users.find(user => user.username === username);
                if (existingUser) {
                    alert("用户名已存在");
                } else {
                    users.push({ username, password });
                    localStorage.setItem('users', JSON.stringify(users)); // 将用户数据存储到 localStorage 或后端
                    alert("注册成功");
                    window.location.href = 'index.html'; // 跳转到登录页面
                }
            });
    } else {
        document.getElementById("message").innerText = "两次输入的密码不一致";
    }
});

// Monitor form handling
if (document.getElementById('monitorForm')) {
    document.getElementById('monitorForm').addEventListener('submit', function(event) {
        event.preventDefault();
        const newsContent = document.getElementById('newsContent').value;
        
        if (newsContent.trim() === '') {
            alert('请输入新闻内容');
            return;
        }

        // Here you would typically send the content to your backend for analysis
        // For now, let's just show a mock result
        const resultDiv = document.getElementById('result');
        resultDiv.innerHTML = `
            <h3>检测结果：</h3>
            <p>新闻真实性评分：85%</p>
            <p>分析结果：该新闻内容可信度较高</p>
        `;
    });
}